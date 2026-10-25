param(
    [Parameter(Mandatory = $true)][string]$ModelPath,
    [string]$ApiBase = 'http://127.0.0.1:8804',
    [string]$OutputPath = "$env:TEMP\ib-orcacyber-benchmark.json",
    [int]$ContextSize = 32768,
    [switch]$UseMtp
)

$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $ModelPath -PathType Leaf) -or !$ModelPath.EndsWith('.gguf', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Pass the completed .gguf file, not an incomplete .part download.'
}

$originalStatus = Invoke-RestMethod -Uri "$ApiBase/v1/runtime/status" -TimeoutSec 10
if ($originalStatus.state -ne 'Running' -or !$originalStatus.last_launch_preview.model_path) {
    throw 'IB must have an existing loaded model to restore after the benchmark.'
}
if ($originalStatus.active_generation -or $originalStatus.active_requests -gt 0) {
    throw 'IB is busy. Wait for the current generation before benchmarking.'
}

$original = $originalStatus.last_launch_preview
$modelName = [System.IO.Path]::GetFileName($ModelPath)
$loadAttempted = $false
try {
    $load = @{
        model = $ModelPath
        context_size = $ContextSize
        gpu_layers = 999
        flash_attn = $true
        parallel_slots = 1
        kv_cache_precision = 'f16'
        kv_cache_type_k = 'f16'
        kv_cache_type_v = 'f16'
        kv_unified = $true
        attach_mmproj = $false
        spec_type = $(if ($UseMtp) { 'draft-mtp' } else { 'disabled' })
        spec_draft_n_max = $(if ($UseMtp) { 2 } else { 0 })
        use_jinja = $true
        reasoning_mode = 'off'
        reasoning_preserve = $false
        force_reload = $true
    } | ConvertTo-Json -Depth 6
    $loadAttempted = $true
    $loadResult = Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/models/load" -ContentType 'application/json' -Body $load -TimeoutSec 360
    $running = Invoke-RestMethod -Uri "$ApiBase/v1/runtime/status" -TimeoutSec 10
    if ($running.state -ne 'Running' -or $running.model -ne $modelName) {
        throw "IB did not activate $modelName after the load request."
    }
    if ($UseMtp -and $running.last_launch_preview.spec_type -ne 'draft-mtp') {
        throw 'The requested built-in MTP profile did not take effect.'
    }
    $gpuMiB = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1).Trim()
    "Loaded $modelName in $([math]::Round($loadResult.load_time_seconds, 1))s, $gpuMiB MiB GPU memory, $($running.last_launch_preview.context_size) context."

    $smoke = @{
        model = $modelName
        messages = @(@{ role = 'user'; content = 'Reply with exactly READY.' })
        max_tokens = 32
        temperature = 0
        stream = $false
    } | ConvertTo-Json -Depth 6
    $smokeResult = Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/chat/completions" -ContentType 'application/json' -Body $smoke -TimeoutSec 120
    "Smoke reply: $($smokeResult.choices[0].message.content)"

    & (Join-Path $PSScriptRoot 'benchmark-cyber-model.ps1') -ApiBase $ApiBase -ExpectedModel $modelName -OutputPath $OutputPath |
        Where-Object { $_ -is [string] }
} finally {
    if ($loadAttempted) {
        $restore = @{
            model = $original.model_path
            context_size = $original.context_size
            gpu_layers = 999
            flash_attn = $true
            parallel_slots = $original.parallel_slots
            kv_cache_precision = $original.kv_cache_precision
            kv_cache_type_k = $original.cache_type_k
            kv_cache_type_v = $original.cache_type_v
            kv_unified = $true
            attach_mmproj = !!$original.mmproj_path
            spec_type = $(if ($original.spec_type) { $original.spec_type } else { 'disabled' })
            spec_draft_n_max = $original.spec_draft_n_max
            use_jinja = $original.use_jinja
            reasoning_mode = $original.reasoning_mode
            reasoning_preserve = $original.reasoning_preserve
            chat_template_kwargs_json = $original.chat_template_kwargs_json
            force_reload = $true
        } | ConvertTo-Json -Depth 6
        Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/models/load" -ContentType 'application/json' -Body $restore -TimeoutSec 360 | Out-Null
        $restored = Invoke-RestMethod -Uri "$ApiBase/v1/runtime/status" -TimeoutSec 10
        if ($restored.model -ne $originalStatus.model -or $restored.state -ne 'Running') {
            throw "IB did not restore $($originalStatus.model) after benchmarking."
        }
        "Restored $($originalStatus.model) with $($restored.last_launch_preview.context_size) context."
    }
}
