# 将公开视频页面的当前分P抽帧到 test_temp，供人工复核动作。
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidatePattern('^BV[A-Za-z0-9]{10}$')][string]$Bvid,
    [ValidateRange(1, 500)][int]$Page = 1,
    [ValidateRange(1, 15)][int]$Fps = 2,
    [ValidateRange(0, 86400)][int]$StartSeconds = 0,
    [ValidateRange(0, 86400)][int]$DurationSeconds = 0
)

$ErrorActionPreference = 'Stop'
$ffmpeg = (Get-Command ffmpeg -CommandType Application).Source
$pageUrl = "https://m.bilibili.com/video/$Bvid/?p=$Page"
$response = Invoke-WebRequest -Uri $pageUrl -TimeoutSec 20
$playInfo = [regex]::Match($response.Content, '(?s)window\.__playinfo__\s*=\s*(\{.*?\})\s*</script>')
if (-not $playInfo.Success) { throw "公开播放页没有可读取的预加载视频信息：$pageUrl" }
$videoData = $playInfo.Groups[1].Value | ConvertFrom-Json -AsHashtable -Depth 100
$stream = $videoData.data.dash.video |
    Where-Object { $_.codecid -eq 7 -and $_.baseUrl } |
    Sort-Object id -Descending |
    Select-Object -First 1
if (-not $stream) { throw "公开播放页没有可读取的视频流：$pageUrl" }

$suffix = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$folder = Join-Path $PSScriptRoot "../test_temp/guide_frames/${Bvid}_p${Page}_${suffix}"
$folder = (New-Item -Path $folder -ItemType Directory).FullName
$scratch = Join-Path $folder 'source.mp4'
try {
    $null = Invoke-WebRequest -Uri $stream.baseUrl -Headers @{ Referer = 'https://m.bilibili.com/'; Range = 'bytes=0-' } -TimeoutSec 75 -OutFile $scratch
    # 多关同时取证时控制每个解码进程的线程及缓冲占用。
    $arguments = @('-hide_banner', '-loglevel', 'error', '-nostdin', '-threads', '2', '-filter_threads', '1', '-ss', $StartSeconds, '-i', $scratch)
    if ($DurationSeconds -gt 0) { $arguments += @('-t', $DurationSeconds) }
    $arguments += @('-an', '-vf', "fps=$Fps", '-threads', '1', '-q:v', '3', (Join-Path $folder 'frame_%05d.jpg'))
    & $ffmpeg @arguments
    if ($LASTEXITCODE -ne 0) { throw "FFmpeg 抽帧失败：$LASTEXITCODE" }
    $count = @(Get-ChildItem -LiteralPath $folder -Filter 'frame_*.jpg' -File).Count
    if (-not $count) { throw '所选时间段没有抽取到画面。' }
    $metadata = [ordered]@{
        source_url = "https://www.bilibili.com/video/$Bvid/?p=$Page"
        fps = $Fps
        start_seconds = $StartSeconds
        frame_count = $count
    }
    $metadata | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $folder 'source.json') -Encoding utf8NoBOM
    Write-Output $folder
} finally {
    if (Test-Path -LiteralPath $scratch -PathType Leaf) { Remove-Item -LiteralPath $scratch }
}
