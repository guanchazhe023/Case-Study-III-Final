param([string]$Folder="ring128_deep/fresh")
$ErrorActionPreference="Stop"
Add-Type -AssemblyName System.Drawing
$dir=Join-Path $PSScriptRoot $Folder
$p=Get-Content (Join-Path $dir 'initialization.json') -Raw | ConvertFrom-Json
$t=$p.seconds
$w=[Drawing.Bitmap]::new(2000,1040)
$g=[Drawing.Graphics]::FromImage($w)
$g.Clear([Drawing.Color]::White)
$g.ScaleTransform(2,2)
$g.TextRenderingHint=[Drawing.Text.TextRenderingHint]::AntiAliasGridFit
function New-InitBrush($c){return [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml($c))}
function Draw-Label($s,$x,$y,$size,$color="#17304e",$bold=$false,$right=$false){
  $weight=if($bold){[Drawing.FontStyle]::Bold}else{[Drawing.FontStyle]::Regular}
  $f=[Drawing.Font]::new("Microsoft YaHei",$size,$weight,[Drawing.GraphicsUnit]::Pixel)
  $fmt=[Drawing.StringFormat]::new()
  if($right){$fmt.Alignment=[Drawing.StringAlignment]::Far}
  $b=New-InitBrush $color
  $g.DrawString($s,$f,$b,[single]$x,[single]$y,$fmt)
  $f.Dispose()
  $b.Dispose()
  $fmt.Dispose()
}
function Draw-Band($x,$y,$length,$c){
  $brush=New-InitBrush $c
  $g.FillRectangle($brush,[single]$x,[single]$y,[single]$length,18)
  $brush.Dispose()
}
$count=$p.cells.PSObject.Properties.Name.Count
Draw-Label "$count Cell 冷启动耗时分解" 37 24 27 "#17304e" $true
Draw-Label ("{0:N2} 秒" -f $p.pool_s) 962 20 31 "#17304e" $true $true
Draw-Label "Fast Mode    /    Qwen3-8B    /    每星 2 × H200    /    $($p.slots) 个并发启动槽位" 38 70 16 "#526982"
Draw-Label "深度计时复测" 962 70 16 "#526982" $false $true
$rows=@(
  @("vLLM 工作进程校验与最终复核",($t.manifest+$t.release_other+$t.confirm),"#2355A1"),
  @("主进程准备各 Cell 的配置", $t.parent_before,"#058578"),
  @("等待公共依赖预加载", $t.preload,"#A96516"),
  @("两次原生调度器构造",$t.schedulers,"#8454B4"),
  @("其余子进程初始化",$t.worker_other,"#607d99"),
  @("进程创建、通信、收尾与空闲",($t.fork_wait+$t.pipe+$t.parent_after+$t.slots_idle),"#8193a4")
) | Sort-Object {$_[1]} -Descending
$y=124
foreach($r in $rows){
  $pct=100*$r[1]/$p.pool_s
  Draw-Label $r[0] 37 ($y-4) 17
  Draw-Band 318 $y 413 "#edf3f8"
  Draw-Band 318 $y ($pct*4.13) $r[2]
  Draw-Label ("{0:N2} s" -f $r[1]) 843 ($y-5) 18 "#354C66" $false $true
  Draw-Label ("{0:N2}%" -f $pct) 962 ($y-5) 18 "#17304e" $true $true
  $y+=50
}
Draw-Label "按各任务占用的启动槽位分摊并行时间。预加载仅计进入 Cell 启动阶段后仍需等待的部分。" 37 438 15 "#435E7A"
Draw-Label "各项合计为本次启动池的实际耗时。单项占比不能直接换算为优化后的提速幅度。" 37 468 15 "#435E7A"
$w.Save((Join-Path $dir "startup.png"),[Drawing.Imaging.ImageFormat]::Png)
$g.Dispose()
$w.Dispose()
