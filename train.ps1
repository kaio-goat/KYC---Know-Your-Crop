$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& $python -m pytest tests/ -v --basetemp=.pytest_tmp    
if (!(Test-Path $python)) { throw 'Run .\setup.ps1 first.' }
& $python -m field_crop.train
if ($LASTEXITCODE) { throw 'Field model training failed.' }
& $python run_notebooks.py
if ($LASTEXITCODE) { throw 'Garden notebook execution failed.' }
& $python -m pytest tests/ -v
if ($LASTEXITCODE) { throw 'Integrated verification failed.' }
