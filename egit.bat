@echo off
chcp 65001 >nul
title Özel Atık Modeli Eğitimi
cd /d "%~dp0"
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
echo ============================================================
echo   Özel atık modeli eğitimi (isteğe bağlı, kullanım için gerekmez)
echo   İnternet gerekir: ilk seferde yaklaşık 1 GB veri indirir.
echo ============================================================
"python\python.exe" -u egitim\egit.py %*
echo.
echo Bitti. Uygulamayı (baslat.bat) yeniden başlatınca yeni model kullanılır.
pause
