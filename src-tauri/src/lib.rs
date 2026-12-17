pub mod api;
pub mod commands;
pub mod config;
pub mod context;
pub mod desktop_tools;
pub mod engine;
pub mod gpu_ownership;
pub mod image_generation;
pub mod logging;
pub mod models;
pub mod normalize;
pub mod providers;
pub mod replay;
pub mod session;
pub mod state;
pub mod templates;

use std::sync::Arc;
use tauri::Manager;
use tauri::RunEvent;
use tokio::sync::RwLock;

fn command_no_window(program: &str) -> std::process::Command {
    let mut cmd = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    cmd
}

/// Extra llama-server executables (besides IB's managed build) that the orphan
/// sweep may match: the configured custom `llama_server_path`, if any.
fn configured_server_paths(llama_server_path: &str) -> Vec<std::path::PathBuf> {
    let trimmed = llama_server_path.trim();
    if trimmed.is_empty() {
        Vec::new()
    } else {
        vec![std::path::PathBuf::from(trimmed)]
    }
}

#[cfg(windows)]
fn clear_stale_managed_runtime_on_startup(api_host: &str, api_port: u16, llama_server_path: &str) {
    let killed = match engine::process::LlamaProcess::kill_orphaned_managed_processes(
        &configured_server_paths(llama_server_path),
    ) {
        Ok(killed) => killed,
        Err(error) => {
            tracing::warn!(
                error = %error,
                "Startup managed llama-server cleanup failed"
            );
            return;
        }
    };

    if killed == 0 {
        return;
    }

    tracing::warn!(
        killed,
        api_port,
        "Startup removed stale managed llama-server process(es)"
    );

    // A force-closed IB process can leave its managed llama-server holding an
    // inherited copy of the public API socket. Windows continues to attribute
    // that listener to the dead IB PID until the child exits. Wait here, before
    // Tauri schedules API startup, so the new instance binds cleanly on its
    // first attempt instead of presenting a stale-owner recovery banner.
    let bind_addr = api::server::socket_bind_address(api_host, api_port);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        if std::net::TcpListener::bind(&bind_addr).is_ok() {
            tracing::info!(
                %bind_addr,
                killed,
                "Startup cleanup released the configured API port"
            );
            return;
        }
        if std::time::Instant::now() >= deadline {
            tracing::warn!(
                %bind_addr,
                killed,
                "Configured API port remained busy after startup managed-runtime cleanup"
            );
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

#[cfg(windows)]
struct SingleInstanceGuard {
    handle: *mut std::ffi::c_void,
}

#[cfg(windows)]
impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = release_mutex(self.handle);
            let _ = close_handle(self.handle);
        }
    }
}

#[cfg(windows)]
fn try_acquire_single_instance() -> Option<SingleInstanceGuard> {
    const ERROR_ALREADY_EXISTS: u32 = 183;
    let name = wide_null("Local\\InferenceBridge.PrimaryInstance");

    unsafe {
        let handle = create_mutex_w(std::ptr::null_mut(), 0, name.as_ptr());
        if handle.is_null() {
            show_single_instance_message();
            return None;
        }

        let error = get_last_error();
        if error == ERROR_ALREADY_EXISTS {
            let _ = close_handle(handle);
            tracing_single_instance_conflict();
            if !focus_existing_windows_instance() {
                show_single_instance_message();
            }
            return None;
        }

        Some(SingleInstanceGuard { handle })
    }
}

#[cfg(not(windows))]
fn try_acquire_single_instance() -> Option<()> {
    Some(())
}

#[cfg(windows)]
fn tracing_single_instance_conflict() {
    eprintln!("InferenceBridge is already running. Opening the existing instance.");
}

#[cfg(windows)]
fn show_single_instance_message() {
    const MB_OK: u32 = 0x0000_0000;
    const MB_ICONINFORMATION: u32 = 0x0000_0040;
    let title = wide_null("InferenceBridge");
    let body = wide_null(
        "InferenceBridge is already running in the Windows notification area.\n\nClick the IB tray icon and choose Open InferenceBridge.",
    );

    unsafe {
        let _ = message_box_w(
            std::ptr::null_mut(),
            body.as_ptr(),
            title.as_ptr(),
            MB_OK | MB_ICONINFORMATION,
        );
    }
}

#[cfg(windows)]
fn focus_existing_windows_instance() -> bool {
    const SW_RESTORE: i32 = 9;
    let title = wide_null("InferenceBridge");
    for _ in 0..20 {
        let hwnd = unsafe { find_window_w(std::ptr::null(), title.as_ptr()) };
        if !hwnd.is_null() {
            unsafe {
                let _ = show_window(hwnd, SW_RESTORE);
                let _ = set_foreground_window(hwnd);
            }
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    false
}

#[cfg(windows)]
fn wide_null(value: &str) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    std::ffi::OsStr::new(value)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

#[cfg(windows)]
unsafe extern "system" {
    fn CreateMutexW(
        lp_mutex_attributes: *mut std::ffi::c_void,
        b_initial_owner: i32,
        lp_name: *const u16,
    ) -> *mut std::ffi::c_void;
    fn ReleaseMutex(h_mutex: *mut std::ffi::c_void) -> i32;
    fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
    fn GetLastError() -> u32;
    fn MessageBoxW(
        h_wnd: *mut std::ffi::c_void,
        lp_text: *const u16,
        lp_caption: *const u16,
        u_type: u32,
    ) -> i32;
    fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> *mut std::ffi::c_void;
    fn ShowWindow(h_wnd: *mut std::ffi::c_void, n_cmd_show: i32) -> i32;
    fn SetForegroundWindow(h_wnd: *mut std::ffi::c_void) -> i32;
}

#[cfg(windows)]
unsafe fn create_mutex_w(
    attrs: *mut std::ffi::c_void,
    initial_owner: i32,
    name: *const u16,
) -> *mut std::ffi::c_void {
    CreateMutexW(attrs, initial_owner, name)
}

#[cfg(windows)]
unsafe fn release_mutex(handle: *mut std::ffi::c_void) -> i32 {
    ReleaseMutex(handle)
}

#[cfg(windows)]
unsafe fn close_handle(handle: *mut std::ffi::c_void) -> i32 {
    CloseHandle(handle)
}

#[cfg(windows)]
unsafe fn get_last_error() -> u32 {
    GetLastError()
}

#[cfg(windows)]
unsafe fn message_box_w(
    hwnd: *mut std::ffi::c_void,
    text: *const u16,
    caption: *const u16,
    ty: u32,
) -> i32 {
    MessageBoxW(hwnd, text, caption, ty)
}

#[cfg(windows)]
unsafe fn find_window_w(class_name: *const u16, window_name: *const u16) -> *mut std::ffi::c_void {
    FindWindowW(class_name, window_name)
}

#[cfg(windows)]
unsafe fn show_window(hwnd: *mut std::ffi::c_void, command: i32) -> i32 {
    ShowWindow(hwnd, command)
}

#[cfg(windows)]
unsafe fn set_foreground_window(hwnd: *mut std::ffi::c_void) -> i32 {
    SetForegroundWindow(hwnd)
}

fn show_main_window(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
    }
}

fn configure_tray(
    app: &tauri::App,
    api_port: u16,
    starts_hidden: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};

    let open = MenuItem::with_id(app, "tray_open", "Open InferenceBridge", true, None::<&str>)?;
    let status = MenuItem::with_id(
        app,
        "tray_status",
        format!("API configured on port {api_port}"),
        false,
        None::<&str>,
    )?;
    let separator = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, "tray_quit", "Exit InferenceBridge", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&open, &status, &separator, &quit])?;
    if let Some(tray) = app.tray_by_id("main") {
        tray.set_menu(Some(menu))?;
        tray.set_tooltip(Some(if starts_hidden {
            format!("InferenceBridge headless service — API {api_port}")
        } else {
            format!("InferenceBridge — API {api_port}")
        }))?;
    }
    Ok(())
}

/// Run InferenceBridge in GUI mode (Tauri window + API server).
#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    logging::init("inference_bridge_lib=info", false);

    // Load config (this is sync, safe outside tokio)
    let app_config = config::AppConfig::load();
    run_desktop(app_config, false, None, None);
}

fn run_desktop(
    app_config: config::AppConfig,
    starts_hidden: bool,
    auto_model: Option<String>,
    auto_model_ctx_size: Option<u32>,
) {
    let _single_instance = match try_acquire_single_instance() {
        Some(guard) => guard,
        None => return,
    };

    // Only the primary instance reaches this point. Clean up a managed
    // llama-server orphaned by a previous forced/crashed IB process before the
    // new UI or public API starts. A second launch while IB is genuinely alive
    // returns above and therefore never interrupts its loaded model.
    #[cfg(windows)]
    clear_stale_managed_runtime_on_startup(
        &app_config.server.host,
        app_config.server.port,
        &app_config.process.llama_server_path,
    );

    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .on_menu_event(|app, event| match event.id().as_ref() {
            "tray_open" => show_main_window(app),
            "tray_quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|app, event| {
            use tauri::tray::{MouseButton, MouseButtonState, TrayIconEvent};
            if matches!(
                event,
                TrayIconEvent::Click {
                    button: MouseButton::Left,
                    button_state: MouseButtonState::Up,
                    ..
                } | TrayIconEvent::DoubleClick {
                    button: MouseButton::Left,
                    ..
                }
            ) {
                show_main_window(app);
            }
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::model::list_models,
            commands::model::get_model_launch_preferences,
            commands::model::set_model_remembered_launch_config,
            commands::model::set_model_saved_launch_configs,
            commands::model::save_named_model_launch_config,
            commands::model::scan_models,
            commands::model::load_model,
            commands::model::set_active_model_reasoning,
            commands::model::unload_model,
            commands::model::universal_stop,
            commands::model::swap_model,
            commands::model::get_process_status,
            commands::model::get_effective_profile,
            commands::model::set_model_vision_override,
            commands::model::reload_last_known_good,
            commands::model::get_last_used_model,
            commands::model::load_last_used_model,
            commands::model::check_llama_server,
            commands::model::update_llama_server,
            commands::model::list_llama_processes,
            commands::model::kill_process,
            commands::model::recover_api_port,
            commands::model::kill_all_llama_processes,
            commands::model::get_gpu_stats,
            commands::chat::send_message,
            commands::chat::stop_generation,
            commands::chat::stop_generation_request,
            commands::session::create_session,
            commands::session::list_sessions,
            commands::session::search_sessions,
            commands::session::delete_session,
            commands::session::rename_session,
            commands::session::set_session_pinned,
            commands::session::get_session_messages,
            commands::session::delete_message,
            commands::session::truncate_messages_from,
            commands::session::set_session_system_prompt,
            commands::session::list_saved_prompts,
            commands::session::save_prompt,
            commands::session::delete_saved_prompt,
            commands::context::get_context_status,
            commands::debug::get_raw_prompt,
            commands::debug::get_parse_trace,
            commands::debug::get_launch_preview,
            commands::debug::get_runtime_doctor,
            commands::debug::template_dry_run,
            commands::debug::get_logs,
            commands::debug::clear_logs,
            commands::debug::debug_api_request,
            commands::settings::get_settings,
            commands::settings::get_api_access_info,
            commands::settings::get_config_file_path,
            commands::settings::update_settings,
            commands::settings::set_api_server_running,
            commands::settings::get_llama_info,
            commands::settings::list_runtime_packs,
            commands::settings::download_llama_build,
            commands::settings::stage_llama_candidate,
            commands::settings::rollback_llama_build,
            commands::knowledge::get_knowledge_runtime_status,
            commands::knowledge::benchmark_knowledge_runtime,
            commands::knowledge::stop_knowledge_runtime,
            commands::knowledge::list_chat_knowledge_documents,
            commands::knowledge::add_chat_knowledge_document,
            commands::knowledge::delete_chat_knowledge_document,
            commands::tools::get_desktop_tool_settings,
            commands::tools::update_desktop_tool_settings,
            commands::tools::get_session_desktop_tool_settings,
            commands::tools::update_session_desktop_tool_settings,
            commands::tools::list_desktop_tool_audit,
            commands::workflows::list_tool_workflows,
            commands::workflows::list_workflow_actions,
            commands::workflows::end_tool_workflow,
            commands::workflows::review_workflow_action,
            commands::workflows::get_timeline_warning,
            commands::workflows::list_request_timelines,
            commands::workflows::get_request_timeline,
            commands::workflows::export_request_regression,
            commands::workflows::replay_request_regression,
            commands::chat::resume_tool_workflow,
            commands::tools::clear_desktop_tool_audit,
            commands::tools::respond_desktop_tool_approval,
            commands::tools::inspect_mcp_server_tools,
            commands::benchmark::run_model_test,
            commands::benchmark::run_agent_tool_loop,
            commands::benchmark::capture_benchmark_runtime,
            commands::benchmark::restore_benchmark_runtime,
            commands::benchmark::load_benchmark_data,
            commands::benchmark::save_benchmark_data,
            commands::benchmark_jobs::load_benchmark_job,
            commands::benchmark_jobs::pause_benchmark_trial,
            commands::benchmark_jobs::create_benchmark_job,
            commands::benchmark_jobs::resume_benchmark_job,
            commands::benchmark_jobs::save_benchmark_job_progress,
            commands::benchmark_jobs::finish_benchmark_job,
            commands::benchmark_jobs::archive_benchmark_job,
            commands::model::get_hf_sidecar_cache_status,
            commands::model::check_hf_sidecar_updates,
            commands::model::sync_hf_sidecar_cache,
            commands::model::rollback_hf_sidecar_cache,
            commands::browse::download_hub_model,
            commands::browse::check_hub_model_update,
            commands::browse::update_hub_model_bundle,
            commands::browse::list_downloads,
            commands::browse::cancel_download,
            commands::browse::pause_download,
            commands::browse::clear_completed_downloads,
            commands::browse::get_hub_access_status,
            commands::browse::sync_local_model_metadata,
            commands::browse::delete_model_file,
            commands::browse::get_hub_model_details,
            commands::browse::open_external_url,
            commands::browse::search_hub_models,
            commands::browse::show_in_folder,
            commands::image::get_image_generation_status,
            commands::image::get_image_jobs,
            commands::image::detect_image_lab_setup,
            commands::image::preview_image_generation,
            commands::image::generate_image,
            commands::image::cancel_image_generation,
            commands::image::cancel_image_job,
            commands::image::certify_image_model_swap,
            commands::image::read_generated_image_data_url,
        ])
        .setup(move |app| {
            configure_tray(app, app_config.server.port, starts_hidden)?;
            if starts_hidden {
                if let Some(window) = app.get_webview_window("main") {
                    let _ = window.hide();
                }
                let exit_handle = app.handle().clone();
                ctrlc::set_handler(move || {
                    eprintln!("\nShutting down InferenceBridge...");
                    exit_handle.exit(0);
                })?;
            }

            // Warn if existing llama-server processes may cause port conflicts
            warn_existing_processes();

            // Now inside the tokio runtime — safe to create watch channels etc.
            let api_autostart = app_config.server.autostart;
            let api_port = app_config.server.port;
            let api_host = app_config.server.host.clone();
            let mut app_state =
                state::AppState::new(app_config).expect("Failed to initialize app state");
            // Only the primary desktop instance owns tool workers. Opening the
            // same database from a CLI/helper must not pause its live workflows.
            app_state
                .session_db
                .lock()
                .map_err(|e| e.to_string())?
                .recover_interrupted_workflows()?;
            // Store the app handle so API/backend paths can emit GUI events.
            app_state.app_handle = Some(app.handle().clone());
            // Also give the llama-server process handle the ability to push live
            // stdout/stderr and state-change events to the GUI.
            app_state.process.set_app_handle(app.handle().clone());
            let shared_state: state::SharedState = Arc::new(RwLock::new(app_state));

            // Register state so Tauri commands can access it
            app.manage(shared_state.clone());
            tauri::async_runtime::spawn(commands::model::install_crash_watchdog(
                shared_state.clone(),
            ));

            // Download metadata is restored before state registration. Resume only
            // transfers that were active when the previous process ended; downloads
            // explicitly paused by the user remain paused in the manager.
            commands::browse::resume_interrupted_downloads(
                app.handle().clone(),
                shared_state.clone(),
            );

            // Mirror headless mode: populate the model registry on GUI launch so
            // the public API can answer /v1/models immediately.
            let scan_state = shared_state.clone();
            let scan_auto_model = auto_model.clone();
            let scan_auto_model_ctx_size = auto_model_ctx_size;
            let start_api_after_scan = starts_hidden && api_autostart;
            let scan_api_host = api_host.clone();
            tauri::async_runtime::spawn(async move {
                let scan_dirs = {
                    let s = scan_state.read().await;
                    s.config.models.scan_dirs.clone()
                };

                let models = tauri::async_runtime::spawn_blocking(move || {
                    models::scanner::scan_all(&scan_dirs)
                })
                .await
                .unwrap_or_default();
                let count = models.len();

                {
                    let mut s = scan_state.write().await;
                    s.model_registry.update(models);
                }
                tracing::info!(count, "Desktop startup auto-scan completed");

                if let Some(model_name) = scan_auto_model {
                    headless_load_model(&scan_state, &model_name, scan_auto_model_ctx_size).await;
                } else if !starts_hidden {
                    load_desktop_startup_model(&scan_state).await;
                }
                if start_api_after_scan {
                    tracing::info!(
                        pid = std::process::id(),
                        host = %scan_api_host,
                        port = api_port,
                        "Headless tray startup scheduling embedded API server"
                    );
                    crate::api::runtime::start_managed(
                        scan_state,
                        scan_api_host,
                        api_port,
                        "headless-tray",
                    )
                    .await;
                }
            });

            if api_autostart && !starts_hidden {
                tracing::info!(
                    pid = std::process::id(),
                    host = %api_host,
                    port = api_port,
                    "GUI startup scheduling embedded API server"
                );
                let api_state = shared_state.clone();
                let api_host = api_host.clone();
                tauri::async_runtime::spawn(async move {
                    crate::api::runtime::start_managed(api_state, api_host, api_port, "gui").await;
                });
            } else if !api_autostart {
                tracing::info!(
                    pid = std::process::id(),
                    host = %api_host,
                    port = api_port,
                    "API autostart disabled for GUI launch"
                );
            } else {
                tracing::info!(
                    pid = std::process::id(),
                    host = %api_host,
                    port = api_port,
                    "Headless tray startup will start API after model scan/load"
                );
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building tauri application")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                // Always stop the managed public API and backend process when the GUI exits.
                let state: Option<tauri::State<'_, state::SharedState>> = app.try_state();
                if let Some(shared) = state {
                    let shared = shared.inner().clone();
                    tauri::async_runtime::block_on(async {
                        let _ = crate::api::runtime::stop_managed(shared.clone()).await;
                        {
                            let mut s = shared.write().await;
                            tracing::info!("GUI exit — shutting down managed llama-server");
                            if let Err(e) = s.process.shutdown().await {
                                tracing::warn!(error = %e, "Error shutting down llama-server");
                            }
                        }
                        crate::engine::knowledge::shutdown(&shared).await;
                        let server_paths = configured_server_paths(
                            &shared.read().await.config.process.llama_server_path,
                        );
                        match crate::engine::process::LlamaProcess::kill_orphaned_managed_processes(
                            &server_paths,
                        ) {
                            Ok(killed) if killed > 0 => {
                                tracing::info!(
                                    killed,
                                    "Killed orphaned llama-server process(es) on GUI exit"
                                );
                            }
                            Ok(_) => {}
                            Err(e) => {
                                tracing::warn!(
                                    error = %e,
                                    "Failed to clean up managed llama-server processes on GUI exit"
                                );
                            }
                        }
                    });
                }
            }
        });
}

/// Run InferenceBridge in headless mode. Windows keeps a hidden tray-capable
/// desktop host so the same live API/model instance can be opened later;
/// other platforms retain the API-only service path.
// Clap exposes these as independent compatibility flags in the public CLI.
#[allow(clippy::too_many_arguments)]
pub fn run_headless(
    port_override: Option<u16>,
    host_override: Option<String>,
    auto_model: Option<String>,
    ctx_size: Option<u32>,
    gpu_layers: Option<i32>,
    threads: Option<u32>,
    backend_preference: Option<String>,
    extra_scan_dirs: Vec<std::path::PathBuf>,
    verbose: bool,
    default_temperature: Option<f32>,
    default_top_p: Option<f32>,
    default_top_k: Option<i32>,
    default_max_tokens: Option<u32>,
) {
    #[cfg(windows)]
    {
        unsafe {
            let _ = windows_attach_console();
        }
        let log_filter = if verbose {
            "inference_bridge_lib=debug,tower_http=debug"
        } else {
            "inference_bridge_lib=info"
        };
        logging::init(log_filter, verbose);

        let mut app_config = config::AppConfig::load();
        if let Some(port) = port_override {
            app_config.server.port = port;
        }
        if let Some(host) = host_override {
            app_config.server.host = host;
        }
        if let Some(gpu_layers) = gpu_layers {
            app_config.process.gpu_layers = gpu_layers;
        }
        if let Some(threads) = threads {
            app_config.process.threads = threads;
        }
        if let Some(backend_preference) = backend_preference {
            app_config.process.backend_preference = backend_preference;
        }
        for directory in extra_scan_dirs {
            if !app_config.models.scan_dirs.contains(&directory) {
                app_config.models.scan_dirs.push(directory);
            }
        }
        if let Some(temperature) = default_temperature {
            app_config.server.default_temperature = Some(temperature);
        }
        if let Some(top_p) = default_top_p {
            app_config.server.default_top_p = Some(top_p);
        }
        if let Some(top_k) = default_top_k {
            app_config.server.default_top_k = Some(top_k);
        }
        if let Some(max_tokens) = default_max_tokens {
            app_config.server.default_max_tokens = Some(max_tokens);
        }
        if let Some(ctx_size) = ctx_size {
            app_config.server.default_ctx_size = Some(ctx_size);
        }
        app_config.server.autostart = true;

        eprintln!();
        eprintln!("  InferenceBridge (headless tray mode)");
        eprintln!("  ====================================");
        eprintln!(
            "  API:  http://{}:{}/v1",
            app_config.server.host, app_config.server.port
        );
        eprintln!("  Tray: IB icon in the Windows notification area");
        eprintln!("  Open: click the tray icon or launch InferenceBridge again");
        eprintln!("  Stop: tray menu > Exit InferenceBridge, or Ctrl+C");
        eprintln!();

        run_desktop(app_config, true, auto_model, ctx_size);
    }

    #[cfg(not(windows))]
    {
        // Re-attach console on Windows release builds (since we have windows_subsystem = "windows")
        #[cfg(windows)]
        {
            unsafe {
                let _ = windows_attach_console();
            }
        }

        let log_filter = if verbose {
            "inference_bridge_lib=debug,tower_http=debug"
        } else {
            "inference_bridge_lib=info"
        };
        logging::init(log_filter, verbose);

        let mut app_config = config::AppConfig::load();
        if let Some(port) = port_override {
            app_config.server.port = port;
        }
        if let Some(host) = host_override {
            app_config.server.host = host;
        }
        if let Some(gl) = gpu_layers {
            app_config.process.gpu_layers = gl;
        }
        if let Some(th) = threads {
            app_config.process.threads = th;
        }
        if let Some(bp) = backend_preference {
            app_config.process.backend_preference = bp;
        }
        // Merge any CLI --scan-dir paths with those from the config file.
        for dir in extra_scan_dirs {
            if !app_config.models.scan_dirs.contains(&dir) {
                app_config.models.scan_dirs.push(dir);
            }
        }
        // Apply CLI sampling/context defaults (override config file values when specified).
        if let Some(t) = default_temperature {
            app_config.server.default_temperature = Some(t);
        }
        if let Some(p) = default_top_p {
            app_config.server.default_top_p = Some(p);
        }
        if let Some(k) = default_top_k {
            app_config.server.default_top_k = Some(k);
        }
        if let Some(m) = default_max_tokens {
            app_config.server.default_max_tokens = Some(m);
        }
        if let Some(c) = ctx_size {
            app_config.server.default_ctx_size = Some(c);
        }

        let api_port = app_config.server.port;
        let api_host = app_config.server.host.clone();

        // Build and run a tokio runtime
        let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");

        rt.block_on(async move {
        let app_state = state::AppState::new(app_config).expect("Failed to initialize app state");
        let shared_state: state::SharedState = Arc::new(RwLock::new(app_state));
        commands::model::install_crash_watchdog(shared_state.clone()).await;

        // Auto-scan models
        {
            let mut s = shared_state.write().await;
            let models = models::scanner::scan_all(&s.config.models.scan_dirs);
            let count = models.len();
            s.model_registry.update(models);
            tracing::info!(count, "Scanned models");
        }

        // Auto-load model if specified. Pass only an explicit CLI context;
        // backend loading applies the model-specific practical default before
        // the generic server fallback.
        if let Some(ref model_name) = auto_model {
            headless_load_model(&shared_state, model_name, ctx_size).await;
        }

        // Print status banner
        {
            let s = shared_state.read().await;
            let model_count = s.model_registry.list().len();
            let loaded = s.loaded_model.as_deref().unwrap_or("none");
            eprintln!();
            eprintln!("  InferenceBridge (headless mode)");
            eprintln!("  ==============================");
            eprintln!("  API:    http://{api_host}:{api_port}/v1");
            eprintln!("  Models: {model_count} available");
            eprintln!("  Loaded: {loaded}");
            eprintln!("  GPU:    {} layers", s.config.process.gpu_layers);
            eprintln!("  CPU:    {} threads", s.config.process.threads);
            eprintln!(
                "  Backend preference: {}",
                s.config.process.backend_preference
            );
            eprintln!();
            eprintln!("  Compatible with OpenAI API clients.");
            eprintln!("  POST /v1/chat/completions");
            eprintln!("  POST /v1/completions");
            eprintln!("  POST /v1/responses");
            eprintln!("  POST /v1/embeddings");
            eprintln!("  POST /v1/messages");
            eprintln!("  GET  /v1/models");
            eprintln!("  GET  /v1/models/{{name}}");
            eprintln!("  POST /v1/models/load | /v1/models/unload");
            eprintln!("  GET  /v1/models/stats");
            eprintln!("  GET  /v1/context/status");
            eprintln!("  GET  /v1/sessions");
            eprintln!("  GET  /v1/health");
            if let Some(t) = s.config.server.default_temperature {
                eprintln!("  Default temperature: {t}");
            }
            if let Some(m) = s.config.server.default_max_tokens {
                eprintln!("  Default max tokens: {m}");
            }
            if let Some(c) = s.config.server.default_ctx_size {
                eprintln!("  Default ctx size:   {c}");
            }
            eprintln!();
            eprintln!("  Press Ctrl+C to stop.");
            eprintln!();
        }

        // Set up Ctrl+C handler
        let shutdown_state = shared_state.clone();
        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel::<()>();
        let shutdown_tx = std::sync::Mutex::new(Some(shutdown_tx));

        ctrlc::set_handler(move || {
            eprintln!("\nShutting down...");
            if let Ok(mut guard) = shutdown_tx.lock() {
                if let Some(tx) = guard.take() {
                    let _ = tx.send(());
                }
            }
        })
        .expect("Failed to set Ctrl+C handler");

        // Start the API server
        let api_state = shared_state.clone();
        let api_host = api_host.clone();
        tracing::info!(
            pid = std::process::id(),
            host = %api_host,
            port = api_port,
            "Headless startup scheduling API server"
        );
        let server_handle = tokio::spawn(async move {
            if let Err(e) =
                api::server::start_api_server(api_state, &api_host, api_port, "headless").await
            {
                tracing::error!(error = %e, "API server failed");
            }
        });

        // Wait for shutdown signal
        let _ = shutdown_rx.await;

        // Clean up: shutdown llama-server process
        {
            let mut s = shutdown_state.write().await;
            if let Err(e) = s.process.shutdown().await {
                tracing::warn!(error = %e, "Error shutting down llama-server");
            }
        }
        crate::engine::knowledge::shutdown(&shutdown_state).await;
        let server_paths = configured_server_paths(
            &shutdown_state.read().await.config.process.llama_server_path,
        );
        match crate::engine::process::LlamaProcess::kill_orphaned_managed_processes(&server_paths) {
            Ok(killed) if killed > 0 => {
                tracing::info!(killed, "Killed orphaned llama-server process(es) on headless shutdown");
            }
            Ok(_) => {}
            Err(e) => {
                tracing::warn!(error = %e, "Failed to clean up managed llama-server processes on headless shutdown");
            }
        }

        server_handle.abort();
        tracing::info!("InferenceBridge stopped.");
    });
    }
}

/// Only load the configured local file. A GUI or API selection made while
/// the initial scan was running takes precedence over this preference.
async fn load_desktop_startup_model(state: &state::SharedState) {
    let (path, mutex) = {
        let s = state.read().await;
        let Some(path) = &s.config.models.startup_model else {
            return;
        };
        if !path.is_absolute() || s.model_registry.find_by_path(path).is_none() {
            tracing::warn!(path = %path.display(), "Desktop startup model not found in scan");
            return;
        }
        (path.clone(), s.model_load_mutex.clone())
    };
    let Ok(transition) = mutex.try_lock() else {
        return;
    };
    if state.read().await.loaded_model.is_some() {
        return;
    }
    if let Err(error) = commands::model::load_idle_model_locked(
        state.clone(),
        path.to_string_lossy().into_owned(),
        None,
        commands::model::RuntimeLoadOverrides::default(),
        &transition,
    )
    .await
    {
        tracing::warn!(%error, "Could not load desktop startup model");
    }
}

/// Load a model by name in headless mode (no Tauri app handle for events).
async fn headless_load_model(state: &state::SharedState, model_name: &str, ctx_size: Option<u32>) {
    tracing::info!(
        model = %model_name,
        ctx = ?ctx_size,
        "Headless model load requested"
    );

    match crate::commands::model::backend_load_model_with_overrides(
        state.clone(),
        model_name.to_string(),
        ctx_size,
        crate::commands::model::RuntimeLoadOverrides::default(),
    )
    .await
    {
        Ok(model) => tracing::info!(model = %model, "Model loaded and ready"),
        Err(error) => {
            tracing::error!(model = %model_name, error = %error, "Headless model load failed");
            let s = state.read().await;
            tracing::error!("Available models:");
            for model in s.model_registry.list() {
                tracing::info!(
                    "  - {} ({:.1} GB)",
                    model.filename,
                    model.size_bytes as f64 / 1e9
                );
            }
        }
    }
}

#[allow(dead_code)]
async fn legacy_headless_load_model(
    state: &state::SharedState,
    model_name: &str,
    ctx_size: Option<u32>,
) {
    use engine::process::LaunchConfig;

    // Resolve model
    let config = {
        let s = state.read().await;
        let model = match s.model_registry.find_by_name(model_name) {
            Some(m) => m.clone(),
            None => {
                tracing::error!(model = model_name, "Model not found. Available models:");
                for m in s.model_registry.list() {
                    tracing::info!("  - {} ({:.1} GB)", m.filename, m.size_bytes as f64 / 1e9);
                }
                return;
            }
        };

        let ctx = ctx_size;
        let profile = s.effective_profile_for_model(&model.filename);
        let use_jinja = s.config.process.use_jinja
            || matches!(
                profile.tool_call_format,
                crate::models::profiles::ToolCallFormat::QwenXml
                    | crate::models::profiles::ToolCallFormat::Gemma4Native
            );
        let template_source = if use_jinja {
            Some("gguf:embedded-jinja".to_string())
        } else {
            None
        };

        LaunchConfig {
            model_path: model.path.clone(),
            hf_repo: None,
            hf_file: model
                .hf_metadata
                .as_ref()
                .and_then(|metadata| metadata.file.clone()),
            context_size: ctx,
            gpu_layers: s.config.process.gpu_layers,
            threads: s.config.process.threads,
            threads_batch: s.config.process.threads_batch,
            port: 0, // auto-assign ephemeral port at launch
            backend_preference: s.config.process.backend_preference.clone(),
            batch_size: s.config.process.batch_size,
            ubatch_size: s.config.process.ubatch_size,
            flash_attn: s.config.process.flash_attn,
            use_mmap: s.config.process.use_mmap,
            use_mlock: s.config.process.use_mlock,
            cont_batching: s.config.process.cont_batching,
            parallel_slots: s.config.process.parallel_slots,
            main_gpu: s.config.process.main_gpu,
            defrag_thold: s.config.process.defrag_thold,
            rope_freq_scale: s.config.process.rope_freq_scale,
            fit_mode: Some(s.config.process.fit_mode.clone())
                .filter(|value| !value.trim().is_empty()),
            cache_ram_mb: s.config.process.cache_ram_mb,
            slot_save_path: s.config.process.slot_save_path.clone(),
            cache_idle_slots: s.config.process.cache_idle_slots,
            lora_paths: s.config.process.lora_paths.clone(),
            lora_init_without_apply: s.config.process.lora_init_without_apply,
            ctxcp: s.config.process.ctxcp,
            use_jinja,
            reasoning_mode: Some(s.config.process.reasoning_mode.clone())
                .filter(|value| !value.trim().is_empty()),
            reasoning_preserve: s.config.process.reasoning_preserve,
            reasoning_effort: s.config.process.reasoning_effort.clone(),
            template_mode: s.config.process.template_mode.clone(),
            template_source,
            template_file: None,
            template_name: s.config.process.template_name.clone(),
            chat_template_kwargs_json: s.config.process.chat_template_kwargs_json.clone(),
            extra_args: s.config.process.extra_args.clone(),
            kv_cache_precision: s.config.process.kv_cache_precision.clone(),
            cache_type_k: s.config.process.cache_type_k.clone(),
            cache_type_v: s.config.process.cache_type_v.clone(),
            kv_unified: s.config.process.kv_unified,
            no_warmup: s.config.process.no_warmup,
            ctx_shift: s.config.process.ctx_shift,
            tensor_split: s.config.process.tensor_split.clone(),
            draft_model_path: s.config.process.draft_model_path.clone(),
            spec_type: s.config.process.spec_type.clone(),
            spec_draft_n_max: s.config.process.spec_draft_n_max,
            draft_max_tokens: s.config.process.draft_max_tokens,
            draft_min_tokens: s.config.process.draft_min_tokens,
            draft_p_min: s.config.process.draft_p_min,
            diffusion_n_predict: s.config.process.diffusion_n_predict,
            diffusion_kv_cache: s.config.process.diffusion_kv_cache.clone(),
            diffusion_visual: s.config.process.diffusion_visual,
            diffusion_extra_args: s.config.process.diffusion_extra_args.clone(),
            attach_mmproj: true,
        }
    };

    let model_display = config
        .model_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| model_name.to_string());

    tracing::info!(
        model = %model_display,
        ctx = config.context_size,
        gpu_layers = config.gpu_layers,
        "Loading model..."
    );

    // Check for llama-server binary, auto-download if needed
    {
        let s = state.read().await;
        if s.process.find_server_binary().is_none() {
            drop(s);
            tracing::info!("llama-server not found, attempting auto-download...");
            match engine::download::check_for_update().await {
                Ok(Some((tag, url, size))) => {
                    tracing::info!(version = %tag, "Downloading llama-server...");
                    // No app handle in headless mode — just log progress
                    let dir = engine::process::LlamaProcess::managed_binary_dir();
                    std::fs::create_dir_all(&dir).ok();
                    match headless_download(&url, &tag, size).await {
                        Ok(path) => {
                            let mut s = state.write().await;
                            s.process.set_server_path(path);
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "Failed to download llama-server");
                            tracing::error!("Install manually: winget install ggml.llamacpp");
                            return;
                        }
                    }
                }
                Ok(None) => {
                    tracing::error!("llama-server not found and no update available");
                    tracing::error!("Install manually: winget install ggml.llamacpp");
                    return;
                }
                Err(e) => {
                    tracing::error!(error = %e, "Failed to check for llama-server");
                    tracing::error!("Install manually: winget install ggml.llamacpp");
                    return;
                }
            }
        }
    }

    // Launch
    {
        let mut s = state.write().await;
        if let Err(e) = s.process.launch(config).await {
            tracing::error!(error = %e, "Failed to launch llama-server");
            return;
        }
    }

    // Read the actual port assigned by the OS after launch.
    let backend_port = {
        let s = state.read().await;
        s.process.port()
    };
    tracing::info!(backend_port, "llama-server launched on auto-assigned port");

    // Wait for healthy
    tracing::info!("Waiting for llama-server to become healthy...");
    let client = reqwest::Client::new();
    let health_url = format!("http://127.0.0.1:{}/health", backend_port);
    let start = std::time::Instant::now();
    let timeout = std::time::Duration::from_secs(300);

    loop {
        if start.elapsed() > timeout {
            tracing::error!("llama-server did not become healthy within 5 minutes");
            let mut s = state.write().await;
            let _ = s.process.shutdown().await;
            return;
        }

        match client.get(&health_url).send().await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(body) = resp.text().await {
                    if body.contains("ok") {
                        break;
                    }
                    if body.contains("loading") {
                        let elapsed = start.elapsed().as_secs();
                        if elapsed.is_multiple_of(5) {
                            tracing::info!("Loading model... ({elapsed}s)");
                        }
                    }
                } else {
                    break;
                }
            }
            Ok(resp) if resp.status().as_u16() == 503 => {
                let elapsed = start.elapsed().as_secs();
                if elapsed.is_multiple_of(5) {
                    tracing::info!("Loading model weights... ({elapsed}s)");
                }
            }
            _ => {}
        }

        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }

    // Mark loaded
    {
        let mut s = state.write().await;
        s.loaded_model = Some(model_display.clone());
        s.process.set_state_running();
    }

    tracing::info!(model = %model_display, "Model loaded and ready");
}

/// Download llama-server in headless mode (no Tauri events, just logging).
async fn headless_download(
    url: &str,
    tag: &str,
    total_size: u64,
) -> anyhow::Result<std::path::PathBuf> {
    use futures_util::StreamExt;

    let dir = engine::process::LlamaProcess::managed_binary_dir();
    std::fs::create_dir_all(&dir)?;
    let temp_file = dir.join("download.tmp");

    let client = reqwest::Client::builder()
        .user_agent("InferenceBridge/0.1")
        .redirect(reqwest::redirect::Policy::limited(10))
        .timeout(std::time::Duration::from_secs(600))
        .build()?;

    let response = client.get(url).send().await?;
    if !response.status().is_success() {
        return Err(anyhow::anyhow!("Download failed: {}", response.status()));
    }

    let total = response.content_length().unwrap_or(total_size);
    let mut stream = response.bytes_stream();
    let mut file = std::fs::File::create(&temp_file)?;
    let mut downloaded: u64 = 0;
    let mut last_log: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        use std::io::Write;
        file.write_all(&chunk)?;
        downloaded += chunk.len() as u64;

        // Log every 10MB
        if downloaded - last_log > 10 * 1024 * 1024 {
            let mb = downloaded / (1024 * 1024);
            let total_mb = total / (1024 * 1024);
            tracing::info!("Downloading llama-server {tag}: {mb}/{total_mb} MB");
            last_log = downloaded;
        }
    }
    drop(file);

    tracing::info!("Extracting...");

    // Reuse the zip extraction from the download module
    let server_path = engine::download::extract_archive(&temp_file, &dir)?;
    let _ = std::fs::remove_file(&temp_file);

    // Write version file
    std::fs::write(dir.join("llama-server.version"), tag)?;

    tracing::info!(path = %server_path.display(), "llama-server installed");
    Ok(server_path)
}

/// Log a warning if existing llama-server processes are running.
/// Does NOT kill them — the user can manage them via the Process Manager UI.
fn warn_existing_processes() {
    let output = command_no_window("tasklist")
        .args(["/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"])
        .output();

    let output = match output {
        Ok(o) => o,
        Err(_) => return,
    };

    let text = String::from_utf8_lossy(&output.stdout);
    let mut count = 0u32;
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 2 {
            let pid_str = parts[1].trim_matches('"').trim();
            if pid_str.parse::<u32>().unwrap_or(0) > 0 {
                count += 1;
            }
        }
    }
    if count > 0 {
        tracing::warn!(
            count = count,
            "Existing llama-server processes detected — may cause port conflicts. \
             Use the Process Manager (Models tab) to manage them."
        );
    }
}

/// Try to re-attach to the parent console on Windows.
/// Needed because release builds use `windows_subsystem = "windows"` which hides the console.
#[cfg(windows)]
unsafe fn windows_attach_console() -> bool {
    // AttachConsole(-1) = ATTACH_PARENT_PROCESS
    extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    unsafe { AttachConsole(u32::MAX) != 0 }
}

// ── CLI subcommand implementations ──────────────────────────────────────

/// `inference-bridge models` — list available models and exit.
pub fn run_list_models() {
    #[cfg(windows)]
    {
        unsafe {
            let _ = windows_attach_console();
        }
    }

    let app_config = config::AppConfig::load();
    let models = models::scanner::scan_all(&app_config.models.scan_dirs);

    if models.is_empty() {
        eprintln!("No models found.");
        eprintln!("Configure scan_dirs in your inference-bridge.toml");
        return;
    }

    eprintln!();
    eprintln!("  Available Models");
    eprintln!("  ────────────────────────────────────────────────────");
    for m in &models {
        use models::profiles::{ThinkTagStyle, ToolCallFormat};
        let size = m.size_bytes as f64 / 1e9;
        let supports_tools = !matches!(m.profile.tool_call_format, ToolCallFormat::NativeApi)
            || m.profile.supports_parallel_tools;
        let supports_reasoning = !matches!(m.profile.think_tag_style, ThinkTagStyle::None);
        let caps = [
            if supports_tools { "tools" } else { "" },
            if supports_reasoning { "reasoning" } else { "" },
            if m.profile.supports_vision {
                "vision"
            } else {
                ""
            },
            if m.supports_mtp {
                "self-mtp"
            } else if m.mtp_companion_candidate.is_some() {
                "mtp-draft"
            } else {
                ""
            },
        ]
        .iter()
        .filter(|s| !s.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(", ");
        let cap_str = if caps.is_empty() {
            String::new()
        } else {
            format!(" [{caps}]")
        };
        let ctx = m
            .profile
            .default_context_window
            .map(|c| format!(" ctx:{c}"))
            .unwrap_or_default();
        eprintln!("  {:<50} {:>6.1} GB{ctx}{cap_str}", m.filename, size);
    }
    eprintln!();
    eprintln!("  {} model(s) found", models.len());
    eprintln!();
}

/// `inference-bridge run` — one-shot inference: load model, run prompt, print output, exit.
// Clap exposes these as independent compatibility flags in the public CLI.
#[allow(clippy::too_many_arguments)]
pub fn run_one_shot(
    model_name: String,
    prompt: String,
    ctx_size: Option<u32>,
    max_tokens: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    seed: Option<i64>,
    _port_override: Option<u16>,
    gpu_layers: Option<i32>,
    threads: Option<u32>,
    backend_preference: Option<String>,
) {
    #[cfg(windows)]
    {
        unsafe {
            let _ = windows_attach_console();
        }
    }

    // Minimal logging — only errors to stderr so stdout is clean for piping
    logging::init("inference_bridge_lib=warn", true);

    let mut app_config = config::AppConfig::load();
    if let Some(gl) = gpu_layers {
        app_config.process.gpu_layers = gl;
    }
    if let Some(th) = threads {
        app_config.process.threads = th;
    }
    if let Some(bp) = backend_preference {
        app_config.process.backend_preference = bp;
    }

    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    rt.block_on(async move {
        let app_state = state::AppState::new(app_config).expect("Failed to initialize app state");
        let shared_state: state::SharedState = Arc::new(RwLock::new(app_state));

        // Scan models
        {
            let mut s = shared_state.write().await;
            let models = models::scanner::scan_all(&s.config.models.scan_dirs);
            s.model_registry.update(models);
        }

        // Load and wait for model
        headless_load_model(&shared_state, &model_name, ctx_size).await;

        // Check model loaded
        {
            let s = shared_state.read().await;
            if s.loaded_model.is_none() {
                eprintln!("Failed to load model.");
                return;
            }
        }

        // Build request
        let s = shared_state.read().await;
        let profile = s.effective_profile_for_model(s.loaded_model.as_deref().unwrap_or(""));

        let messages = vec![templates::engine::ChatMessage {
            role: "user".to_string(),
            content: prompt,
        }];
        let rendered = templates::engine::render_prompt(&messages, &profile);

        let request = engine::client::CompletionRequest {
            prompt: rendered,
            n_predict: Some(max_tokens as i32),
            temperature: temperature.or(profile.default_temperature),
            top_p: top_p.or(profile.default_top_p),
            top_k: top_k.or(profile.default_top_k),
            min_p: profile.default_min_p,
            presence_penalty: profile.default_presence_penalty,
            frequency_penalty: None,
            repeat_penalty: None,
            seed,
            stream: false,
            stop: profile.stop_markers.clone(),
            special: true,
            image_data: vec![],
            grammar: None,
            json_schema: None,
        };

        let client = engine::client::LlamaClient::new(s.process.port());
        drop(s);

        match client.complete(&request).await {
            Ok(resp) => {
                let text = normalize::think_strip::strip_think_tags_with_style(
                    &resp.content,
                    profile.think_tag_style,
                );
                // Print to stdout — clean for piping
                print!("{text}");
                if let Some(timings) = &resp.timings {
                    if let Some(tps) = timings.predicted_per_second {
                        eprintln!("\n\n({:.1} tok/s)", tps);
                    }
                }
            }
            Err(e) => {
                eprintln!("Generation failed: {e}");
            }
        }

        // Shutdown
        let mut s = shared_state.write().await;
        let _ = s.process.shutdown().await;
    });
}

/// Run the host-specific image swap recovery suite without requiring GUI automation.
pub fn run_image_swap_certification_cli(model_name: String, ctx_size: Option<u32>) {
    #[cfg(windows)]
    {
        unsafe {
            let _ = windows_attach_console();
        }
    }

    logging::init("inference_bridge_lib=info", true);
    let app_config = config::AppConfig::load();
    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    let certified = rt.block_on(async move {
        let app_state = match state::AppState::new(app_config) {
            Ok(state) => state,
            Err(error) => {
                eprintln!("Could not initialize InferenceBridge: {error}");
                return false;
            }
        };
        let shared_state: state::SharedState = Arc::new(RwLock::new(app_state));
        {
            let mut state = shared_state.write().await;
            let models = models::scanner::scan_all(&state.config.models.scan_dirs);
            state.model_registry.update(models);
        }

        if let Err(error) = commands::model::backend_load_model_with_overrides(
            shared_state.clone(),
            model_name,
            ctx_size,
            commands::model::RuntimeLoadOverrides::default(),
        )
        .await
        {
            eprintln!("Could not load the certification model: {error}");
            return false;
        }

        let report = commands::image::certify_image_model_swap_inner(shared_state.clone()).await;
        let certified = match report {
            Ok(report) => {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => println!("{json}"),
                    Err(error) => eprintln!("Could not format the certification report: {error}"),
                }
                report.certified
            }
            Err(error) => {
                eprintln!("Image swap certification could not run: {error}");
                false
            }
        };
        {
            let mut state = shared_state.write().await;
            let _ = state.process.shutdown().await;
        }
        certified
    });
    if !certified {
        std::process::exit(2);
    }
}

/// Sync the allowlisted small Hugging Face sidecars without launching the GUI.
/// Model weights are never part of this path.
pub fn run_hf_sidecar_sync_cli(model_names: Vec<String>, check_only: bool) {
    #[cfg(windows)]
    {
        unsafe {
            let _ = windows_attach_console();
        }
    }

    let app_config = config::AppConfig::load();
    let requested = model_names
        .iter()
        .map(|name| name.trim().to_ascii_lowercase())
        .filter(|name| !name.is_empty())
        .collect::<std::collections::HashSet<_>>();
    let models = models::scanner::scan_all(&app_config.models.scan_dirs);
    let targets = models
        .iter()
        .filter(|model| {
            requested.is_empty() || requested.contains(&model.filename.to_ascii_lowercase())
        })
        .map(|model| models::sidecars::SidecarTarget {
            filename: model.filename.clone(),
            repo_id: model
                .hf_metadata
                .as_ref()
                .and_then(|metadata| metadata.repo_id.clone()),
            preferred_template_path: model
                .hf_metadata
                .as_ref()
                .and_then(|metadata| metadata.template_path.clone()),
        })
        .collect::<Vec<_>>();

    if targets.is_empty() {
        eprintln!("No matching local models were found for sidecar sync.");
        std::process::exit(2);
    }

    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    match rt.block_on(models::sidecars::update_targets(
        targets,
        app_config.hub.hf_api_key,
        !check_only,
    )) {
        Ok(report) => {
            match serde_json::to_string_pretty(&report) {
                Ok(json) => println!("{json}"),
                Err(error) => eprintln!("Could not format sidecar sync report: {error}"),
            }
            if report.files_failed > 0 {
                std::process::exit(2);
            }
        }
        Err(error) => {
            eprintln!("Hugging Face sidecar sync failed: {error}");
            std::process::exit(2);
        }
    }
}

/// `inference-bridge status` — query a running server's health and display info.
pub fn run_status(port: u16) {
    #[cfg(windows)]
    {
        unsafe {
            let _ = windows_attach_console();
        }
    }

    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    rt.block_on(async move {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(3))
            .build()
            .unwrap_or_default();

        // Query /v1/health
        let health_url = format!("http://127.0.0.1:{port}/v1/health");
        match client.get(&health_url).send().await {
            Ok(resp) if resp.status().is_success() => {
                match resp.json::<serde_json::Value>().await {
                    Ok(json) => {
                        let status = json["status"].as_str().unwrap_or("unknown");
                        let model = json["model"].as_str().unwrap_or("none");
                        eprintln!();
                        eprintln!("  InferenceBridge Status");
                        eprintln!("  ──────────────────────────");
                        eprintln!("  API:    http://127.0.0.1:{port}/v1");
                        eprintln!("  Status: {status}");
                        eprintln!("  Model:  {model}");
                        if let Some(kv) = json.get("kv_cache") {
                            let used = kv["used_tokens"].as_u64().unwrap_or(0);
                            let total = kv["total_tokens"].as_u64().unwrap_or(0);
                            let ratio = kv["fill_ratio"].as_f64().unwrap_or(0.0);
                            eprintln!("  KV:     {used}/{total} tokens ({:.0}%)", ratio * 100.0);
                        }
                        eprintln!();
                    }
                    Err(_) => {
                        eprintln!("Server responded but returned invalid JSON.");
                    }
                }
            }
            Ok(resp) => {
                eprintln!("Server returned status: {}", resp.status());
            }
            Err(_) => {
                eprintln!("No InferenceBridge server running on port {port}.");
                eprintln!("Start one with: inference-bridge serve");
            }
        }
    });
}

/// `inference-bridge update` — check for llama-server updates and download.
pub fn run_update() {
    #[cfg(windows)]
    {
        unsafe {
            let _ = windows_attach_console();
        }
    }

    logging::init("inference_bridge_lib=info", false);

    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    rt.block_on(async move {
        match engine::download::check_for_update().await {
            Ok(Some((tag, url, size))) => {
                let size_mb = size / (1024 * 1024);
                eprintln!("Update available: {tag} ({size_mb} MB)");
                eprintln!("Downloading...");
                match headless_download(&url, &tag, size).await {
                    Ok(path) => {
                        eprintln!("Installed: {}", path.display());
                    }
                    Err(e) => {
                        eprintln!("Download failed: {e}");
                    }
                }
            }
            Ok(None) => {
                let current =
                    engine::download::current_version().unwrap_or_else(|| "unknown".to_string());
                eprintln!("llama-server is up-to-date ({current}).");
            }
            Err(e) => {
                eprintln!("Failed to check for updates: {e}");
            }
        }
    });
}

// Clap exposes these as independent compatibility flags in the public CLI.
#[allow(clippy::too_many_arguments)]
pub fn run_model_test_cli(
    model: String,
    prompt: String,
    ctx_size: Option<u32>,
    max_tokens: u32,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    seed: Option<i64>,
    port_override: Option<u16>,
    gpu_layers: Option<i32>,
    threads: Option<u32>,
    backend_preference: Option<String>,
    verbose: bool,
    output_json: bool,
) {
    use crate::engine::benchmark::test_model;
    use std::sync::Arc;
    use tokio::runtime::Runtime;
    use tokio::sync::RwLock;

    let rt = Runtime::new().expect("Failed to create tokio runtime");
    if verbose {
        eprintln!("[DEBUG] Starting run_model_test_cli");
        eprintln!("[DEBUG] Args: model={model}, ctx_size={ctx_size:?}, max_tokens={max_tokens}, temperature={temperature:?}, top_p={top_p:?}, top_k={top_k:?}, seed={seed:?}, port={port_override:?}, gpu_layers={gpu_layers:?}, threads={threads:?}, backend_preference={backend_preference:?}");
    }
    rt.block_on(async move {
        let mut app_config = config::AppConfig::load();
        if verbose {
            eprintln!("[DEBUG] Loaded config");
        }
        if let Some(port) = port_override {
            app_config.server.port = port;
            if verbose {
                eprintln!("[DEBUG] Set port to {port}");
            }
        }
        if let Some(gl) = gpu_layers {
            app_config.process.gpu_layers = gl;
            if verbose {
                eprintln!("[DEBUG] Set gpu_layers to {gl}");
            }
        }
        if let Some(th) = threads {
            app_config.process.threads = th;
            if verbose {
                eprintln!("[DEBUG] Set threads to {th}");
            }
        }
        if let Some(bp) = backend_preference {
            app_config.process.backend_preference = bp;
            if verbose {
                eprintln!("[DEBUG] Set backend_preference");
            }
        }
        let app_state = state::AppState::new(app_config).expect("Failed to initialize app state");
        if verbose {
            eprintln!("[DEBUG] Created app_state");
        }
        let shared_state: state::SharedState = Arc::new(RwLock::new(app_state));
        // Scan models
        {
            let mut s = shared_state.write().await;
            let models = models::scanner::scan_all(&s.config.models.scan_dirs);
            s.model_registry.update(models);
            if verbose {
                eprintln!("[DEBUG] Scanned and updated model registry");
            }
        }
        if verbose {
            eprintln!("[DEBUG] Calling test_model");
        }
        match test_model(
            shared_state,
            &model,
            ctx_size.unwrap_or(8192),
            None,
            false,
            &prompt,
            max_tokens,
            false,
            crate::engine::benchmark::BenchmarkSamplingSettings {
                temperature,
                top_p,
                top_k,
                seed,
                ..Default::default()
            },
            Default::default(),
            None,
        )
        .await
        {
            Ok(stats) => {
                if verbose {
                    eprintln!("[DEBUG] test_model returned Ok");
                }
                if output_json {
                    match serde_json::to_string_pretty(&stats) {
                        Ok(json) => println!("{json}"),
                        Err(error) => {
                            eprintln!("Failed to serialize benchmark results: {error}");
                            std::process::exit(1);
                        }
                    }
                } else {
                    println!("Model: {}", stats.model);
                    println!("Context size: {}", stats.context_size);
                    println!("Prompt: {}", stats.prompt);
                    println!("Response: {}", stats.response);
                    println!(
                        "Prompt tokens: {}",
                        stats
                            .prompt_tokens
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "Unknown".to_string())
                    );
                    println!(
                        "Completion tokens: {}",
                        stats
                            .completion_tokens
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "Unknown".to_string())
                    );
                    println!(
                        "Total tokens: {}",
                        stats
                            .total_tokens
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "Unknown".to_string())
                    );
                    if let Some(prompt_tps) = stats.prompt_tokens_per_second {
                        println!("Prompt tokens/sec: {:.2}", prompt_tps);
                    }
                    if let Some(decode_tps) = stats.decode_tokens_per_second {
                        println!("Decode tokens/sec: {:.2}", decode_tps);
                    }
                    if let Some(end_to_end_tps) = stats.end_to_end_tokens_per_second {
                        println!("End-to-end tokens/sec: {:.2}", end_to_end_tps);
                    }
                    if let Some(prefill_ms) = stats.prefill_ms {
                        println!("Prefill: {:.2} ms", prefill_ms);
                    }
                    if let Some(decode_ms) = stats.decode_ms {
                        println!("Decode: {:.2} ms", decode_ms);
                    }
                    println!("Elapsed: {} ms", stats.elapsed_ms);
                }
            }
            Err(e) => {
                if verbose {
                    eprintln!("[DEBUG] test_model returned Err");
                }
                eprintln!("Model test failed: {e}");
            }
        }
        if verbose {
            eprintln!("[DEBUG] run_model_test_cli finished");
        }
    });
}
