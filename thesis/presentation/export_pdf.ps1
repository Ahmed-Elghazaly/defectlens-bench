param(
    [string]$PptxPath = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "thesis\final-delivery\DefectLens_Black_White_Green.pptx"),
    [string]$PdfPath = (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "thesis\final-delivery\DefectLens_Black_White_Green.pdf")
)

$ErrorActionPreference = "Stop"
$inPptx = (Resolve-Path -LiteralPath $PptxPath).Path
$outPdf = [System.IO.Path]::GetFullPath($PdfPath)

$hadPP = @(Get-Process -Name POWERPNT -ErrorAction SilentlyContinue).Count -gt 0
$pp = New-Object -ComObject PowerPoint.Application
$pres = $null
try {
    $pres = $pp.Presentations.Open($inPptx, $true, $false, $false)
    # 32 = ppSaveAsPDF
    $pres.SaveAs($outPdf, 32)
    Write-Output "Exported PDF successfully: $outPdf (slides=$($pres.Slides.Count))"
} finally {
    if ($pres -ne $null) { $pres.Close() }
    if (-not $hadPP) { $pp.Quit() }
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($pp) | Out-Null
}
