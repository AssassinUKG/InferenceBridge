param(
    [Parameter(Mandatory = $true)]
    [string]$ServerPath,
    [Parameter(Mandatory = $true)]
    [string]$EmbeddingModelPath,
    [Parameter(Mandatory = $true)]
    [string]$RerankerModelPath
)

$ErrorActionPreference = "Stop"

function Wait-Healthy([int]$Port, [System.Diagnostics.Process]$Process) {
    for ($attempt = 0; $attempt -lt 120; $attempt++) {
        if ($Process.HasExited) {
            throw "llama-server exited with code $($Process.ExitCode)"
        }
        Start-Sleep -Milliseconds 500
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($health.status -eq "ok") {
                return
            }
        } catch {
            # Startup connection failures are expected until the model is ready.
        }
    }
    throw "llama-server did not become healthy on port $Port"
}

function Stop-Child([System.Diagnostics.Process]$Process) {
    if (-not $Process.HasExited) {
        Stop-Process -Id $Process.Id -Force
        $Process.WaitForExit(5000) | Out-Null
    }
}

function Get-Cosine($Left, $Right) {
    if ($Left.Count -ne $Right.Count -or $Left.Count -eq 0) {
        return 0.0
    }
    $dot = 0.0
    $leftNorm = 0.0
    $rightNorm = 0.0
    for ($index = 0; $index -lt $Left.Count; $index++) {
        $leftValue = [double]$Left[$index]
        $rightValue = [double]$Right[$index]
        $dot += $leftValue * $rightValue
        $leftNorm += $leftValue * $leftValue
        $rightNorm += $rightValue * $rightValue
    }
    return $dot / ([Math]::Sqrt($leftNorm) * [Math]::Sqrt($rightNorm))
}

function Start-TestServer([string]$ModelPath, [int]$Port, [string[]]$ModeArgs) {
    $id = [Guid]::NewGuid().ToString("N")
    $stdout = Join-Path $env:TEMP "ib-knowledge-$id.stdout.log"
    $stderr = Join-Path $env:TEMP "ib-knowledge-$id.stderr.log"
    $arguments = @(
        "-m", $ModelPath,
        "-c", "2048",
        "-b", "512",
        "-ub", "512",
        "-t", "8",
        "-ngl", "0",
        "--host", "127.0.0.1",
        "--port", "$Port",
        "--no-webui"
    ) + $ModeArgs
    $process = Start-Process -FilePath $ServerPath -ArgumentList $arguments `
        -WindowStyle Hidden -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr -PassThru
    try {
        Wait-Healthy -Port $Port -Process $process
    } catch {
        $tail = if (Test-Path -LiteralPath $stderr) {
            (Get-Content -LiteralPath $stderr -Tail 40) -join "`n"
        } else {
            "No stderr log was created"
        }
        Stop-Child $process
        throw "$($_.Exception.Message)`n$tail"
    }
    return [pscustomobject]@{
        Process = $process
        Stdout = $stdout
        Stderr = $stderr
    }
}

$embeddingServer = Start-TestServer -ModelPath $EmbeddingModelPath -Port 18881 `
    -ModeArgs @("--embedding", "--pooling", "last")
try {
    $query = "Instruct: Given a technical project query, retrieve relevant code and documentation that answer the query.`nQuery: How does the scheduler cancel a running request?"
    $inputs = @(
        $query,
        "The request scheduler stores cancellation tokens and removes them after terminal completion.",
        "Chocolate cake is baked with flour, eggs, cocoa, and sugar.",
        "A GPU quantization table describes Q4_K_M memory usage."
    )
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $embeddingResponse = Invoke-RestMethod -Method Post `
        -Uri "http://127.0.0.1:18881/v1/embeddings" `
        -ContentType "application/json" `
        -Body (@{ model = "qwen3-embedding"; input = $inputs } | ConvertTo-Json -Depth 6 -Compress) `
        -TimeoutSec 120
    $watch.Stop()
    $queryVector = $embeddingResponse.data[0].embedding
    $embeddingServer.Process.Refresh()
    $embeddingResult = [ordered]@{
        passed = $queryVector.Count -eq 1024
        dimensions = $queryVector.Count
        elapsed_ms = $watch.ElapsedMilliseconds
        scheduler_similarity = [Math]::Round((Get-Cosine $queryVector $embeddingResponse.data[1].embedding), 4)
        cake_similarity = [Math]::Round((Get-Cosine $queryVector $embeddingResponse.data[2].embedding), 4)
        quantization_similarity = [Math]::Round((Get-Cosine $queryVector $embeddingResponse.data[3].embedding), 4)
        working_set_mb = [Math]::Round($embeddingServer.Process.WorkingSet64 / 1MB, 1)
    }
    $embeddingResult.passed = $embeddingResult.passed -and `
        ($embeddingResult.scheduler_similarity -gt $embeddingResult.cake_similarity) -and `
        ($embeddingResult.scheduler_similarity -gt $embeddingResult.quantization_similarity)
} finally {
    Stop-Child $embeddingServer.Process
}

$rerankerServer = Start-TestServer -ModelPath $RerankerModelPath -Port 18882 `
    -ModeArgs @("--reranking", "--pooling", "rank")
try {
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $rerankerResponse = Invoke-RestMethod -Method Post `
        -Uri "http://127.0.0.1:18882/rerank" `
        -ContentType "application/json" `
        -Body (@{
            model = "qwen3-reranker"
            query = "How does the scheduler cancel a running request?"
            documents = @(
                "The request scheduler stores cancellation tokens and removes them after terminal completion.",
                "Chocolate cake is baked with flour, eggs, cocoa, and sugar.",
                "A GPU quantization table describes Q4_K_M memory usage."
            )
            top_n = 3
        } | ConvertTo-Json -Depth 6 -Compress) `
        -TimeoutSec 120
    $watch.Stop()
    $rows = @($rerankerResponse.results)
    $relevant = $rows | Where-Object index -eq 0 | Select-Object -First 1
    $irrelevant = $rows | Where-Object index -eq 1 | Select-Object -First 1
    $rerankerServer.Process.Refresh()
    $rerankerResult = [ordered]@{
        passed = $null -ne $relevant -and $null -ne $irrelevant -and `
            [double]$relevant.relevance_score -gt [double]$irrelevant.relevance_score -and `
            ([double]$relevant.relevance_score - [double]$irrelevant.relevance_score) -gt 0.1
        elapsed_ms = $watch.ElapsedMilliseconds
        relevant_score = if ($null -ne $relevant) { [double]$relevant.relevance_score } else { $null }
        irrelevant_score = if ($null -ne $irrelevant) { [double]$irrelevant.relevance_score } else { $null }
        results = $rows
        working_set_mb = [Math]::Round($rerankerServer.Process.WorkingSet64 / 1MB, 1)
    }
} finally {
    Stop-Child $rerankerServer.Process
}

[pscustomobject]@{
    llama_server = (& $ServerPath --version 2>&1 | Select-Object -Last 2) -join " | "
    embedding = $embeddingResult
    reranker = $rerankerResult
} | ConvertTo-Json -Depth 10
