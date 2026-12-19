# Render the flat chart produced by draw_parallel.py with the Windows CJK font.
Add-Type -AssemblyName System.Drawing
$ErrorActionPreference = 'Stop'
$folder = Join-Path $PSScriptRoot 'profile_754_light'
[xml]$doc = Get-Content -LiteralPath (Join-Path $folder 'parallel.svg') -Raw -Encoding UTF8
$scale = 1.5
$canvas = [Drawing.Bitmap]::new([int]($scale * [int]$doc.svg.width), [int]($scale * [int]$doc.svg.height))
$g = [Drawing.Graphics]::FromImage($canvas)
$g.ScaleTransform($scale,$scale)
$g.TextRenderingHint = [Drawing.Text.TextRenderingHint]::AntiAliasGridFit
$fonts = @{}
$brushes = @{}
$format = [Drawing.StringFormat]::GenericTypographic.Clone()
$format.LineAlignment = [Drawing.StringAlignment]::Center
try {
    foreach ($el in $doc.svg.ChildNodes) {
        $color = $el.fill
        if (!$brushes.ContainsKey($color)) {
            $brushes[$color] = [Drawing.SolidBrush]::new([Drawing.ColorTranslator]::FromHtml($color))
        }
        $brush = $brushes[$color]
        if ($el.LocalName -eq 'rect') {
            $g.FillRectangle($brush,[single]$el.x,[single]$el.y,[single]$el.width,[single]$el.height)
        } else {
            $key = $el.'font-size' + '/' + $el.'font-weight'
            if (!$fonts.ContainsKey($key)) {
                $style = if ($el.'font-weight' -eq '700') { [Drawing.FontStyle]::Bold } else { [Drawing.FontStyle]::Regular }
                $fonts[$key] = [Drawing.Font]::new('Microsoft YaHei',[single]$el.'font-size',$style,[Drawing.GraphicsUnit]::Pixel)
            }
            $format.Alignment = switch($el.'text-anchor') {
                'middle' { [Drawing.StringAlignment]::Center }
                'end' { [Drawing.StringAlignment]::Far }
                default { [Drawing.StringAlignment]::Near }
            }
            $g.DrawString($el.InnerText,$fonts[$key],$brush,[single]$el.x,[single]$el.y,$format)
        }
    }
    $canvas.Save((Join-Path $folder 'parallel.png'),[Drawing.Imaging.ImageFormat]::Png)
} finally {
    foreach($obj in @($fonts.Values) + @($brushes.Values)) { $obj.Dispose() }
    $format.Dispose()
    $g.Dispose()
    $canvas.Dispose()
}
