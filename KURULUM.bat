@echo off
chcp 65001 >nul
title Akıllı Atık Algılama - Kurulum
cd /d "%~dp0"
set PYTHONHOME=
set PYTHONPATH=
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
echo ============================================================
echo   Akıllı Atık Algılama - Kurulum
echo   İnternet veya Python gerekmez, her şey bu klasörün içinde.
echo ============================================================
echo.
if not exist "python\python.exe" goto eksik
if not exist "data\models\ozel_atik\model.pt" goto eksik
echo Dosyalar denetleniyor (ilk seferde 1-3 dakika sürebilir)...
"python\python.exe" -c "import cv2, torch, torchvision, transformers, ultralytics, flask, flask_cors, gtts; print('Tüm bileşenler çalışıyor.')"
if errorlevel 1 goto hata
echo Masaüstü kısayolu oluşturuluyor...
set "HEDEF=%~dp0baslat.bat"
set "KLASOR=%~dp0."
powershell -NoProfile -ExecutionPolicy Bypass -Command "$w=New-Object -ComObject WScript.Shell; $s=$w.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'Atik Algilama.lnk')); $s.TargetPath=$env:HEDEF; $s.WorkingDirectory=$env:KLASOR; $s.Save()"
if errorlevel 1 echo Kısayol oluşturulamadı; uygulamayı bu klasördeki baslat.bat ile açabilirsiniz.
echo.
echo KURULUM TAMAM. Uygulamayı "Atik Algilama" kısayolu veya baslat.bat ile açın.
echo Bu klasörü taşırsanız KURULUM.bat dosyasını yeniden çalıştırın.
pause
exit /b 0
:eksik
echo HATA: Dosyalar eksik. Zip'i önce tamamen bir klasöre çıkartın
echo (sağ tık, "Tümünü ayıkla"), sonra KURULUM.bat dosyasını oradan çalıştırın.
pause
exit /b 1
:hata
echo.
echo HATA: Bileşenler çalışmadı. Bilgisayar 64 bit Windows 10/11 olmalı.
echo Yukarıdaki hata yazısının ekran görüntüsünü size bu dosyayı gönderen kişiye iletin.
pause
exit /b 1
