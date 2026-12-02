# Descarga los niveles procesados de Super Mario Bros del Video Game Level
# Corpus (VGLC, licencia MIT) en data\vglc\smb. Versión para Windows de
# descargar_vglc.sh. Los diseños originales son de Nintendo, así que se usan
# solo con fines académicos y no se versionan.
# Uso: powershell -ExecutionPolicy Bypass -File scripts\descargar_vglc.ps1
. (Join-Path $PSScriptRoot 'lib\comun.ps1')

$base = 'https://raw.githubusercontent.com/TheVGLC/TheVGLC/master'
$destino = Join-Path $Raiz 'data\vglc\smb'
New-Item -ItemType Directory -Force -Path $destino | Out-Null
foreach ($n in '1-1', '1-2', '1-3', '2-1', '3-1', '3-3', '4-1', '4-2', '5-1', '5-3', '6-1', '6-2', '6-3', '7-1', '8-1') {
    Descargar "$base/Super%20Mario%20Bros/Processed/mario-$n.txt" (Join-Path $destino "mario-$n.txt")
}
Descargar "$base/Super%20Mario%20Bros/smb.json" (Join-Path $destino 'smb.json')
Descargar "$base/License.md" (Join-Path $destino 'LICENSE.md')
Info "VGLC descargado en $destino"
