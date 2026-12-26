@echo off
chcp 65001 >nul
title Akıllı Atık Algılama Sistemi
cd /d "%~dp0"
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
if not exist "python\python.exe" (
  echo HATA: Zip'i önce tamamen bir klasöre çıkartın, sonra baslat.bat dosyasını çalıştırın.
  pause
  exit /b 1
)
echo ============================================================
echo   Akıllı Atık Algılama Sistemi
echo   Arayüz adresi: http://127.0.0.1:5000
echo   Tarayıcı, uygulama hazır olunca kendiliğinden açılır.
echo   Kapatmak için bu pencereyi kapatın.
echo ============================================================
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 180;$i++){try{$c=New-Object Net.Sockets.TcpClient('127.0.0.1',5000);$c.Close();Start-Process 'http://127.0.0.1:5000';break}catch{Start-Sleep 1}}"
"python\python.exe" app.py
pause
