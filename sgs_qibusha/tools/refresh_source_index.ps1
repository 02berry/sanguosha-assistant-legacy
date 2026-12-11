# 从哔哩哔哩公开视频页读取合集目录，并生成关卡到来源的索引。
[CmdletBinding()]
param(
    [ValidateRange(1, 10000)][int]$StageCount = 550,
    [string]$OutputPath = (Join-Path $PSScriptRoot '../data/source_index.json')
)

$ErrorActionPreference = 'Stop'
$publicPage = 'https://www.bilibili.com/video/'
$seriesList = @(
    @{ entry = 'BV1fvD3BREvN'; key = 'yang'; type = 'numbered_parts' },
    @{ entry = 'BV193XTBkEmb'; key = 'weirdo'; type = 'numbered_cn_parts' },
    @{ entry = 'BV1n1QUBqEsb'; key = 'k'; type = 'range' },
    @{ entry = 'BV1iPuB64EeC'; key = 'qing'; type = 'range' }
)
$partOffsets = @{
    BV1fvD3BREvN = 0
    BV1SfSDBUEh2 = 200
    BV18auG6GE5m = 400
}
$reviewedPartTypos = @{
    'BV1fvD3BREvN:122' = @('112', 122)
    'BV1fvD3BREvN:148' = @(',148', 148)
    'BV1fvD3BREvN:199' = @('119', 199)
    'BV1SfSDBUEh2:38' = @('38', 238)
    'BV1SfSDBUEh2:131' = @('131', 331)
    'BV1SfSDBUEh2:139' = @('139', 339)
    'BV1SfSDBUEh2:154' = @('154', 354)
}
# 逐个核过两条尾段视频的关卡详情与胜利结算帧，秒数按视频原始时长。
$reviewedSegments = @{
    BV1Kb1xzEE73 = @{
        541 = @(0, 27.5, '持节阻战', '普通')
        542 = @(28, 62.5, '引裾直谏', '困难')
        543 = @(63, 99.5, '鲠言溃敌', '普通')
        544 = @(100, 151.5, '死谏无悔', '困难')
        545 = @(152, 205.5, '逆耳囚牢', '噩梦')
    }
    BV1HU1TzXEgT = @{
        541 = @(0, 26.5, '持节阻战', '普通')
        542 = @(27, 61.5, '引裾直谏', '困难')
        543 = @(62, 90.5, '鲠言溃敌', '普通')
        544 = @(91, 136.5, '死谏无悔', '困难')
        545 = @(137, 191.5, '逆耳囚牢', '噩梦')
    }
    BV169kszhEpH = @{
        546 = @(0, 36, '仓皇出逃', '普通')
        547 = @(37, 101, '祸乱朝纲', '困难')
        548 = @(102, 133.5, '托名起事', '普通')
        549 = @(134.5, 206.5, '群狼环伺', '困难')
        550 = @(207.5, 285, '无酒何成诗', '噩梦')
    }
}
$digits = @{ '一'=1; '二'=2; '三'=3; '四'=4; '五'=5; '六'=6; '七'=7; '八'=8; '九'=9 }

function Convert-ChineseNumber([string]$Value) {
    $total = 0
    $pending = 0
    foreach ($character in $Value.ToCharArray()) {
        $digit = [string]$character
        switch ($digit) {
            '百' { $total += [Math]::Max(1, $pending) * 100; $pending = 0 }
            '十' { $total += [Math]::Max(1, $pending) * 10; $pending = 0 }
            '零' { $pending = 0 }
            default { $pending = $digits[$digit] }
        }
    }
    return $total + $pending
}

function Find-StageRange([string]$Title) {
    $hit = [regex]::Match($Title, '(\d+)\s*[~～\-–—到至]\s*(\d+)')
    if ($hit.Success) {
        return [int]$hit.Groups[1].Value, [int]$hit.Groups[2].Value
    }
}

$index = [ordered]@{
    schema_version = 1
    game = '三国杀移动版'
    mode = '七步杀'
    stage_count = $StageCount
    official_mode_url = 'https://www.sanguosha.cn/pc/news-detail-2285.html'
    evidence = '公开视频合集分P和标题索引。分P名勘误来自前后页序号，带时间戳的记录已查看关卡详情及胜利画面。索引用于定位攻略证据。'
    series = [ordered]@{}
    videos = [ordered]@{}
    stages = [ordered]@{}
}
foreach ($id in 1..$StageCount) {
    $index.stages[[string]$id] = [System.Collections.Generic.List[object]]::new()
}

foreach ($source in $seriesList) {
    $url = $publicPage + $source.entry + '/'
    $response = Invoke-WebRequest -Uri $url -TimeoutSec 20
    $payload = [regex]::Match($response.Content, '(?s)window\.__INITIAL_STATE__\s*=\s*(\{.*?\});\s*\(')
    if (-not $payload.Success) { throw "未能解析公开合集页面 $url" }
    $state = $payload.Groups[1].Value | ConvertFrom-Json -AsHashtable -Depth 100
    $videoData = $state.videoData
    $season = $videoData.ugc_season
    $entries = @($season.sections | ForEach-Object { $_.episodes })
    if (-not $entries.Count) { throw "公开合集没有目录 $url" }
    $seen = New-Object 'System.Collections.Generic.HashSet[int]'

    foreach ($video in $entries) {
        $bvid = $video.bvid
        $index.videos[$bvid] = [ordered]@{
            series = $source.key
            title = $video.title
            url = $publicPage + $bvid + '/'
        }

        foreach ($part in $video.pages) {
            $stageRange = @()
            $locator = 'part_title'
            $label = $part.part
            if ($source.type -eq 'range') {
                $stageRange = @(Find-StageRange $label)
                if ($video.pages.Count -eq 1) {
                    $videoRange = @(Find-StageRange $video.title)
                    if ($videoRange.Count) { $stageRange = $videoRange }
                }
                $locator = 'range_title'
            } elseif ($source.type -eq 'numbered_cn_parts') {
                $match = [regex]::Match($label, '第([一二三四五六七八九十百零]+)关')
                if ($match.Success) {
                    $id = Convert-ChineseNumber $match.Groups[1].Value
                    $stageRange = @($id, $id)
                }
            } else {
                $reviewed = $reviewedPartTypos["${bvid}:$($part.page)"]
                $partRange = @(Find-StageRange $label)
                if ($reviewed -and $reviewed[0] -ceq $label) {
                    $stageRange = @($reviewed[1], $reviewed[1])
                    $locator = 'corrected_part_title'
                } elseif ($partOffsets.ContainsKey($bvid) -and $partOffsets[$bvid] + [int]$part.page -eq $label -and $label -match '^\d+$') {
                    $stageRange = @([int]$label, [int]$label)
                } elseif ($partRange.Count) {
                    $stageRange = $partRange
                    $locator = 'range_title'
                }
            }

            if ($stageRange.Count -ne 2) {
                Write-Verbose "无法定位 $bvid 分P $($part.page)《$label》"
                continue
            }
            $first = $stageRange[0]
            $last = [Math]::Min($stageRange[1], $StageCount)
            if ($first -lt 1 -or $first -gt $last) { continue }
            foreach ($id in $first..$last) {
                $locatorRecord = [ordered]@{
                    bvid = $bvid
                    page = [int]$part.page
                    duration_seconds = [int]$part.duration
                    locator = $locator
                }
                if ($locator -eq 'range_title') { $locatorRecord.range = $stageRange }
                if ($locator -eq 'corrected_part_title') { $locatorRecord.original_part_title = $label }
                if ($reviewedSegments.ContainsKey($bvid) -and $reviewedSegments[$bvid].ContainsKey($id)) {
                    $segment = $reviewedSegments[$bvid][$id]
                    $locatorRecord.seek_seconds = $segment[0]
                    $locatorRecord.victory_seen_seconds = $segment[1]
                    $locatorRecord.observed_stage_name = $segment[2]
                    $locatorRecord.observed_difficulty = $segment[3]
                }
                $index.stages[[string]$id].Add($locatorRecord)
                [void]$seen.Add($id)
            }
        }
    }
    $index.series[$source.key] = [ordered]@{
        author = $videoData.owner.name
        title = $season.title
        entry_url = $url
        episode_count = $entries.Count
        indexed_stages = $seen.Count
    }
}

$uncovered = @(foreach ($id in 1..$StageCount) {
    if (-not $index.stages[[string]$id].Count) { $id }
})
$index.stages_without_source = $uncovered
$fullOutput = [IO.Path]::GetFullPath($OutputPath)
$null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $fullOutput)
$index | ConvertTo-Json -Depth 14 | Set-Content -LiteralPath $fullOutput -Encoding utf8NoBOM
Write-Output "已索引 $($StageCount - $uncovered.Count)/$StageCount 关，$($index.videos.Count) 个视频，$($uncovered.Count) 关缺少来源。"
