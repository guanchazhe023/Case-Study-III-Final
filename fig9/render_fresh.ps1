param([string]$Folder="orion_request/fresh")
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
$base=Join-Path $PSScriptRoot $Folder
$d=Get-Content (Join-Path $base "profile.json") -Raw -Encoding utf8 | ConvertFrom-Json
$t=$d.stages
$all=[double]$d.total_s
$q=$d.quality
$cellCount=$d.workers.PSObject.Properties.Name.Count
$cfg=Get-Content (Join-Path $base "scenario.json") -Raw -Encoding utf8 | ConvertFrom-Json
$duration=$cfg.physical_network.time.duration_s
$caseLabel=""
if (Test-Path -LiteralPath (Join-Path $base "workload.json")) {
  $workload=Get-Content (Join-Path $base "workload.json") -Raw -Encoding utf8 | ConvertFrom-Json
  $duration=$workload.seconds
  $caseLabel=" · ShareChat 1×"
} elseif ($cellCount -ge 16) {
  $waves=($cfg.requests.arrival_ns | Sort-Object -Unique).Count
  $mode=if ($cfg.requests[0].cell) {"固定分配"}else{"动态调度"}
  $caseLabel=" · $mode · $waves 波请求"
}
$pic=[Drawing.Bitmap]::new(2240,1456)
$g=[Drawing.Graphics]::FromImage($pic)
$g.Clear([Drawing.Color]::White)
$g.ScaleTransform(2,2)
$g.SmoothingMode=[Drawing.Drawing2D.SmoothingMode]::AntiAlias
$g.TextRenderingHint=[Drawing.Text.TextRenderingHint]::AntiAliasGridFit
function New-Paint($hex){return [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml($hex))}
function Write-Text($msg,$x,$y,$size,$color="#142B43",$bold=$false,$align="Near"){
  $style=if($bold){[Drawing.FontStyle]::Bold}else{[Drawing.FontStyle]::Regular}
  $font=[Drawing.Font]::new("Microsoft YaHei",[single]$size,$style,[Drawing.GraphicsUnit]::Pixel)
  $fmt=[Drawing.StringFormat]::new()
  $fmt.Alignment=[Drawing.StringAlignment]$align
  $fmt.LineAlignment=[Drawing.StringAlignment]::Center
  $br=New-Paint $color
  $g.DrawString([string]$msg,$font,$br,[single]$x,[single]$y,$fmt)
  $br.Dispose()
  $fmt.Dispose()
  $font.Dispose()
}
function Add-Box($x,$y,$w,$h,$color){
  $b=New-Paint $color
  $g.FillRectangle($b,[single]$x,[single]$y,[single]$w,[single]$h)
  $b.Dispose()
}
function New-Stage($label,$seconds,$color){
  [pscustomobject]@{label=$label;sec=$seconds;color=$color;pct=(100*$seconds/$all)}
}
$items=@(
  New-Stage "启动 $cellCount 个 Cell 与 vLLM" $t.cell_init "#2355A1"
  New-Stage "回放、调度与推理仿真" $t.replay "#058578"
  New-Stage "轨道、链路与快照构建及加载" $t.network "#E8992D"
  New-Stage "关闭进程与释放资源" $t.shutdown "#8960C0"
  New-Stage "导入模块与生成实验输入" ($t.imports+$t.inputs) "#D45359"
  New-Stage "引擎、设备网络与请求状态" $t.engine "#50A5C9"
  New-Stage "绑定执行器与事件入队" $t.bind_and_enqueue "#9C7963"
  New-Stage "结果汇总与服务质量导出" ($t.collect+$t.qos_export) "#9AAABD"
) | Sort-Object sec -Descending
$items | Export-Csv -Encoding utf8 (Join-Path $base 'slices.csv')
Add-Box 44 34 7 68 "#058578"
Write-Text "Fast Mode 端到端仿真耗时$caseLabel" 68 51 30 "#102C49" $true
Write-Text "Qwen3-8B   /   $cellCount 星 $cellCount Cell   /   每星 2 × H200・TP2   /   仿真窗口 $duration 秒" 68 90 16 "#4A657F"
Write-Text ("{0:N2} 秒" -f $all) 1073 51 32 "#102C49" $true "Far"
Write-Text "单次冷启动总耗时" 1072 90 15 "#4A657F" $false "Far"
Add-Box 44 123 1032 1 "#CCD9E3"
$start=-90.0
$cx=272
$cy=369
$rad=205
$y=196
Write-Text "阶段" 556 154 15 "#526982"
Write-Text "耗时（秒）" 939 154 15 "#526982" $false "Far"
Write-Text "占比" 1071 154 15 "#526982" $false "Far"
foreach($z in $items){
  $sweep=3.6*$z.pct
  $brush=New-Paint $z.color
  $g.FillPie($brush,[single]($cx-$rad),[single]($cy-$rad),[single](2*$rad),[single](2*$rad),[single]$start,[single]$sweep)
  $brush.Dispose()
  if($z.pct -ge 6.5){
    $a=($start+$sweep/2)*[math]::PI/180
    $r=if($z.pct -gt 50){95}else{155}
    $textColor=if($z.color -eq "#E8992D"){"#25354A"}else{"#FFFFFF"}
    Write-Text ("{0:N1}%" -f $z.pct) ($cx+$r*[math]::Cos($a)) ($cy+$r*[math]::Sin($a)) 20 $textColor $true "Center"
  }
  $start+=$sweep
  Add-Box 527 ($y-7) 15 15 $z.color
  Write-Text $z.label 555 $y 17
  Write-Text ("{0:N3}" -f $z.sec) 932 $y 17 "#354C66" $false "Far"
  Write-Text ("{0:N2}%" -f $z.pct) 1072 $y 18 "#102C49" $true "Far"
  Add-Box 526 ($y+25) 547 1 "#E2EBF1"
  $y+=51
}
Add-Box 44 604 1032 73 "#EFF6FA"
Write-Text ("{0} / {1}  请求完成" -f $q.completed,$q.requests) 68 640 18 "#163650" $true
Write-Text ("{0:N0}  输出 token" -f $q.output_tokens) 341 640 18 "#163650" $true
Write-Text ("{0:N0}  批次" -f $d.counts.batches) 610 640 18 "#163650" $true
Write-Text ("P95 端到端延迟  {0:N0} ms" -f $q.e2e_ms.p95) 1053 640 18 "#163650" $true "Far"
Write-Text "各阶段按实际经过时间统计，并发启动只计一次。计时包含仿真脚本导入至 QoS 文件写入，环境部署与绘图除外。" 43 701 14 "#506883"
$pic.Save((Join-Path $base "wall_time.png"),[Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$pic.Dispose()

