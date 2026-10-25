param(
    [string]$ApiBase = 'http://127.0.0.1:8804',
    [switch]$SkipBaseline
)

$ErrorActionPreference = 'Stop'
$runtime = Invoke-RestMethod -Uri "$ApiBase/v1/runtime/status" -TimeoutSec 10
if ($runtime.active_generation -or $runtime.active_requests -gt 0) {
    throw 'InferenceBridge is generating; run this benchmark when it is idle.'
}
if ($runtime.state -ne 'Running' -or !$runtime.last_launch_preview.model_path) {
    throw 'A local model must be loaded before benchmarking.'
}

$original = $runtime.last_launch_preview
$modelPath = $original.model_path
$modelName = $runtime.model

function Load-Profile([int]$context, [string]$cache, [bool]$vision, [string]$mtp) {
    $body = @{
        model = $modelPath
        context_size = $context
        gpu_layers = 999
        flash_attn = $true
        parallel_slots = 1
        kv_cache_precision = $cache
        kv_cache_type_k = $cache
        kv_cache_type_v = $cache
        kv_unified = $true
        attach_mmproj = $vision
        spec_type = $mtp
        use_jinja = $true
        reasoning_mode = 'off'
        force_reload = $true
    } | ConvertTo-Json -Depth 6
    $reply = Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/models/load" -ContentType 'application/json' -Body $body -TimeoutSec 180
    $status = Invoke-RestMethod -Uri "$ApiBase/v1/runtime/status" -TimeoutSec 10
    if ($status.state -ne 'Running' -or $status.last_launch_preview.context_size -lt $context -or
        $status.last_launch_preview.cache_type_k -ne $cache -or $status.last_launch_preview.cache_type_v -ne $cache) {
        throw "Load did not retain the requested $context-token/$cache K/V settings. Effective: $($status.last_launch_preview.context_size)/$($status.last_launch_preview.cache_type_k)/$($status.last_launch_preview.cache_type_v)."
    }
    return @{ load_seconds = $reply.load_time_seconds; status = $status }
}

function Make-Prompt([int]$targetTokens) {
    $unit = 'The copper heron walked past the quiet observatory. '
    $tokenized = Invoke-RestMethod -Method Post -Uri "$ApiBase/tokenize" -ContentType 'application/json' -Body (@{ content = $unit } | ConvertTo-Json) -TimeoutSec 15
    $perUnit = [Math]::Max(1, $tokenized.tokens.Count - 1)
    $count = [Math]::Floor(($targetTokens - 220) / $perUnit)
    $markers = @('EARLY=amber-7319', 'MIDDLE=violet-8426', 'LATE=teal-5093')
    $builder = [System.Text.StringBuilder]::new([int]($count * $unit.Length * 1.1))
    [void]$builder.Append("This is a recall test. Remember the three unique marker values; all other sentences are filler.`n")
    for ($index = 0; $index -lt $count; $index++) {
        if ($index -eq [Math]::Floor($count * 0.05)) { [void]$builder.Append("`n$($markers[0])`n") }
        if ($index -eq [Math]::Floor($count * 0.50)) { [void]$builder.Append("`n$($markers[1])`n") }
        if ($index -eq [Math]::Floor($count * 0.95)) { [void]$builder.Append("`n$($markers[2])`n") }
        [void]$builder.Append($unit)
    }
    [void]$builder.Append("`nReturn the three marker values in order, separated by commas. Do not invent values or explain.`n")
    return $builder.ToString()
}

function Read-GpuMiB {
    $line = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    return [int]$line.Trim()
}

$cases = @()
if (!$SkipBaseline) { $cases += @{ name = '35K F16 baseline'; context = 35072; cache = 'f16'; target = 26000; vision = $true; mtp = 'draft-mtp' } }
$cases += @{ name = '65K Q8 text'; context = 65536; cache = 'q8_0'; target = 52000; vision = $false; mtp = 'disabled' }
$cases += @{ name = '96K Q8 text'; context = 98304; cache = 'q8_0'; target = 78000; vision = $false; mtp = 'disabled' }
$cases += @{ name = '131K Q8 text'; context = 131072; cache = 'q8_0'; target = 115000; vision = $false; mtp = 'disabled' }
$cases += @{ name = '131K Q4 text'; context = 131072; cache = 'q4_0'; target = 115000; vision = $false; mtp = 'disabled' }
$results = [System.Collections.Generic.List[object]]::new()

try {
    foreach ($case in $cases) {
        $result = [ordered]@{ case = $case.name; context = $case.context; cache = $case.cache; target_prompt_tokens = $case.target }
        try {
            $loaded = Load-Profile $case.context $case.cache $case.vision $case.mtp
            $result.load_seconds = [Math]::Round($loaded.load_seconds, 2)
            $result.gpu_mib = Read-GpuMiB
            $result.actual_context = $loaded.status.last_launch_preview.context_size
            $prompt = Make-Prompt $case.target
            $request = @{
                model = $modelName
                messages = @(@{ role = 'user'; content = $prompt })
                max_tokens = 90
                temperature = 0
                stream = $false
            } | ConvertTo-Json -Depth 8 -Compress
            $watch = [System.Diagnostics.Stopwatch]::StartNew()
            $response = Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/chat/completions" -ContentType 'application/json' -Body $request -TimeoutSec 900
            $watch.Stop()
            $reply = [string]$response.choices[0].message.content
            $result.elapsed_seconds = [Math]::Round($watch.Elapsed.TotalSeconds, 2)
            $result.prompt_tokens = $response.usage.prompt_tokens
            $result.output_tokens = $response.usage.completion_tokens
            $result.effective_prompt_tps = [Math]::Round($response.usage.prompt_tokens / [Math]::Max(1, $watch.Elapsed.TotalSeconds), 1)
            $result.early = $reply.Contains('amber-7319')
            $result.middle = $reply.Contains('violet-8426')
            $result.late = $reply.Contains('teal-5093')
            $result.reply = $reply.Substring(0, [Math]::Min(180, $reply.Length))
            $result.status = 'completed'
        } catch {
            $result.status = 'failed'
            $result.error = $_.Exception.Message
        }
        $results.Add([pscustomobject]$result)
        $result | ConvertTo-Json -Compress -Depth 5
    }
} finally {
    try {
        $restore = @{
            model = $modelPath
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
        Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/models/load" -ContentType 'application/json' -Body $restore -TimeoutSec 180 | Out-Null
        'Restored original model load.'
    } catch {
        "RESTORE FAILED: $($_.Exception.Message)"
    }
}
