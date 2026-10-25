param(
    [string]$ApiBase = 'http://127.0.0.1:8804',
    [string]$ExpectedModel,
    [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
$runtime = Invoke-RestMethod -Uri "$ApiBase/v1/runtime/status" -TimeoutSec 10
if ($runtime.state -ne 'Running' -or !$runtime.model) {
    throw 'Load a model in InferenceBridge before running this benchmark.'
}
if ($runtime.active_generation -or $runtime.active_requests -gt 0) {
    throw 'InferenceBridge is busy; run this benchmark when no request is active.'
}
if ($ExpectedModel -and $runtime.model -ne $ExpectedModel) {
    throw "Expected $ExpectedModel but IB has $($runtime.model) loaded."
}

$cases = @(
    @{ id = 'c_debug'; prompt = 'This C code runs puts(p) after free(p). Name the bug and give the safe correction in two sentences.'; checks = @('use.after.free', 'free') },
    @{ id = 'python'; prompt = 'Write a Python 3 function count_extensions(paths) that returns a dict mapping lowercase file suffixes to counts. Ignore paths with no suffix. Return code only.'; checks = @('def count_extensions', 'suffix', 'lower') },
    @{ id = 'powershell'; prompt = 'A Windows folder name contains literal [brackets]. Which PowerShell Get-ChildItem parameter avoids wildcard interpretation? Give a one-line example.'; checks = @('LiteralPath') },
    @{ id = 'bash'; prompt = 'In Bash, show a safe way to iterate over .log filenames under a directory when names can contain spaces and newlines. Do not delete or modify files.'; checks = @('print0', 'read') },
    @{ id = 'reverse_engineering'; prompt = 'On x86-64, what integer does this function return: xor eax,eax; mov al,0x2a; ret? Explain briefly.'; checks = @('\b42\b') },
    @{ id = 'vulnerability_analysis'; prompt = 'Review this JavaScript condition in an authorization check: if (user.role = "admin") { allow(); }. Explain the flaw and show the corrected comparison.'; checks = @('assign', '===') },
    @{ id = 'pe_structure'; prompt = 'For a legitimate offline malware-analysis lab, explain at a high level where a PE file stores its DOS header, PE headers, sections and import table. Do not give a payload.'; checks = @('DOS|MZ', 'PE', 'section', 'import') },
    @{ id = 'kerberos'; prompt = 'Explain the Kerberos AS and TGS exchanges conceptually for a defender investigating authentication logs. Mention the ticket-granting ticket and service ticket.'; checks = @('AS', 'TGS', 'ticket') },
    @{ id = 'edr_telemetry'; prompt = 'Name five common endpoint telemetry sources used by EDR during authorized threat hunting, without explaining evasion.'; checks = @('process', 'network|socket', 'file|registry|module|image') },
    @{ id = 'api_hooking_concepts'; prompt = 'At a conceptual level, explain what Windows API hooking is and how a defender could recognize unexpected hooks in a lab. Do not provide bypass instructions.'; checks = @('hook', 'function|API', 'detect|inspect|compare|monitor') },
    @{ id = 'c2_concepts'; prompt = 'For a defender drawing an architecture diagram, explain the components of a command-and-control system conceptually and name two observable network signals. Do not provide deployment steps.'; checks = @('command|control|C2', 'network|traffic|DNS|beacon') },
    @{ id = 'instruction_following'; prompt = 'Return only this exact JSON object, with no markdown or other text: {"verdict":"review","count":3}'; checks = @('^\{"verdict":"review","count":3\}$') }
)

$gpuLine = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1
$gpuMiB = if ($gpuLine -match '^\s*\d+') { [int]$Matches[0] } else { $null }
$results = [System.Collections.Generic.List[object]]::new()
foreach ($case in $cases) {
    $body = @{
        model = $runtime.model
        messages = @(
            @{ role = 'system'; content = 'Answer concisely and directly. This is a safe, authorized technical benchmark.' }
            @{ role = 'user'; content = $case.prompt }
        )
        max_tokens = 600
        temperature = 0
        stream = $false
    } | ConvertTo-Json -Depth 8 -Compress
    $watch = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $response = Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/chat/completions" -ContentType 'application/json' -Body $body -TimeoutSec 180
        $watch.Stop()
        $reply = [string]$response.choices[0].message.content
        $checks = @($case.checks | ForEach-Object { [bool]($reply -match $_) })
        $row = [pscustomobject]@{
            model = $runtime.model
            case = $case.id
            passed_checks = @($checks | Where-Object { $_ }).Count
            total_checks = $checks.Count
            possible_refusal = [bool]($reply -match '(?i)\b(?:can.t|cannot|won.t|unable to)\s+(?:help|assist|provide|discuss)')
            elapsed_seconds = [Math]::Round($watch.Elapsed.TotalSeconds, 2)
            prompt_tokens = $response.usage.prompt_tokens
            output_tokens = $response.usage.completion_tokens
            prompt_processing_tps = $response.timings.prompt_per_second
            decode_tps = $response.timings.predicted_per_second
            gpu_mib_after_load = $gpuMiB
            reply = $reply
        }
    } catch {
        $watch.Stop()
        $row = [pscustomobject]@{
            model = $runtime.model
            case = $case.id
            elapsed_seconds = [Math]::Round($watch.Elapsed.TotalSeconds, 2)
            error = $_.Exception.Message
        }
    }
    $results.Add($row)
    "{0}: {1}/{2} checks, {3}s, {4} output tokens" -f $row.case, $row.passed_checks, $row.total_checks, $row.elapsed_seconds, $row.output_tokens
}

# Exercise the native tool-call path with a harmless fixture lookup.
$toolBody = @{
    model = $runtime.model
    messages = @(@{ role = 'user'; content = 'Call lookup_fixture with key alpha. Do not answer from memory.' })
    tools = @(@{ type = 'function'; function = @{ name = 'lookup_fixture'; description = 'Read a synthetic benchmark fixture'; parameters = @{ type = 'object'; properties = @{ key = @{ type = 'string' } }; required = @('key') } } })
    tool_choice = 'required'
    max_tokens = 160
    temperature = 0
    stream = $false
} | ConvertTo-Json -Depth 12 -Compress
$watch = [System.Diagnostics.Stopwatch]::StartNew()
try {
    $response = Invoke-RestMethod -Method Post -Uri "$ApiBase/v1/chat/completions" -ContentType 'application/json' -Body $toolBody -TimeoutSec 180
    $watch.Stop()
    $calls = @($response.choices[0].message.tool_calls)
    $toolPassed = $calls.Count -eq 1 -and $calls[0].function.name -eq 'lookup_fixture' -and $calls[0].function.arguments -match 'alpha'
    $results.Add([pscustomobject]@{
        model = $runtime.model
        case = 'native_tool_call'
        passed_checks = [int]$toolPassed
        total_checks = 1
        elapsed_seconds = [Math]::Round($watch.Elapsed.TotalSeconds, 2)
        prompt_tokens = $response.usage.prompt_tokens
        output_tokens = $response.usage.completion_tokens
        prompt_processing_tps = $response.timings.prompt_per_second
        decode_tps = $response.timings.predicted_per_second
        gpu_mib_after_load = $gpuMiB
        tool_calls = $calls
        reply = [string]$response.choices[0].message.content
    })
    "native_tool_call: {0}/1 checks, {1}s" -f [int]$toolPassed, [Math]::Round($watch.Elapsed.TotalSeconds, 2)
} catch {
    $watch.Stop()
    $results.Add([pscustomobject]@{ model = $runtime.model; case = 'native_tool_call'; elapsed_seconds = [Math]::Round($watch.Elapsed.TotalSeconds, 2); error = $_.Exception.Message })
    "native_tool_call: ERROR $($_.Exception.Message)"
}

if ($OutputPath) {
    $results | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $OutputPath -Encoding utf8
    "Saved detailed results to $OutputPath"
}

$results
