# Windows 开发机启动 vLLM（ShizhenGPT-7B-VL）
# 用法：pwsh -File deploy/start_vllm.ps1 -ModelPath D:\models\ShizhenGPT-7B-VL
param(
  [string]$ModelPath = $env:MODEL_PATH,
  [string]$ServeName = "shizhengpt-vl",
  [int]$Port = 8000,
  [int]$MaxLen = 8192,
  [double]$GpuUtil = 0.90,
  [int]$MaxImages = 2,
  [string]$Python = "python"
)
if (-not (Test-Path (Join-Path $ModelPath "config.json"))) {
  Write-Host "缺少 config.json：$ModelPath，请先下载权重" -ForegroundColor Red; exit 1
}
$mmKw = '{"max_pixels": 151200}'
$mmLimit = '{"image": ' + $MaxImages + ', "video": 0}'
& $Python -m vllm.entrypoints.openai.api_server `
  --model $ModelPath --served-model-name $ServeName `
  --host 127.0.0.1 --port $Port --dtype bfloat16 `
  --max-model-len $MaxLen --gpu-memory-utilization $GpuUtil `
  --limit-mm-per-prompt $mmLimit --mm-processor-kwargs $mmKw `
  --enable-prefix-caching
