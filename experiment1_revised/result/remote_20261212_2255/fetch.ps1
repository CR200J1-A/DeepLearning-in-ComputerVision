$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$remote='ubuntu@10.70.7.61'
$folder='casia_20261212_2255'
$opts=@('-o','ConnectTimeout=15','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-o','StrictHostKeyChecking=yes','-o','NumberOfPasswordPrompts=1')
$models=@('basic','resnet','dscnn')
$ask=Join-Path $PSScriptRoot 'ask.cmd'
[IO.File]::WriteAllText($ask,'@echo %CASIA_LOGIN%')
$env:SSH_ASKPASS=$ask
$env:SSH_ASKPASS_REQUIRE='force'
$env:DISPLAY=':0'
$login=$env:CASIA_LOGIN
Remove-Item Env:CASIA_LOGIN -ErrorAction SilentlyContinue
function Write-RunLog([string]$msg){
    Add-Content -LiteralPath 'transfer.log' -Encoding UTF8 -Value "$(Get-Date -Format s) $msg"
}
if(!$login){ throw 'Missing login for SSH session' }
$probe='cd casia_20261212_2255 && (date -Is; for f in logs/*.log; do echo "$f"; tail -n 2 "$f"; done; cat basic.sha256 resnet.sha256 dscnn.sha256 2>/dev/null; if test -f FAILED; then cat FAILED; fi; echo CHECKED)'
Write-RunLog "watcher PID $PID started"
while($true){
    try{
        $env:CASIA_LOGIN=$login
        $status=@(& ssh.exe @opts -p 2013 $remote $probe)
        Remove-Item Env:CASIA_LOGIN
        if($LASTEXITCODE -ne 0 -or $status[-1] -ne 'CHECKED'){throw 'SSH status unavailable'}
        Set-Content -LiteralPath 'progress.txt' -Value $status -Encoding UTF8
        foreach($name in $models){
            if(Test-Path "$name.complete"){continue}
            $line=$status | Where-Object {$_ -match "^([0-9a-f]{64})  $name\.tar$"} | Select-Object -First 1
            if(!$line){continue}
            $hash=$line.Substring(0,64)
            Write-RunLog "Downloading $name"
            $env:CASIA_LOGIN=$login
            & scp.exe -q @opts -P 2013 "${remote}:$folder/$name.tar" "$name.part"
            Remove-Item Env:CASIA_LOGIN
            if($LASTEXITCODE -ne 0){throw "SCP failed for $name"}
            if((Get-FileHash -LiteralPath "$name.part" -Algorithm SHA256).Hash -ne $hash){throw "Checksum mismatch for $name"}
            $members=@(& tar.exe -tf "$name.part")
            if($LASTEXITCODE -ne 0 -or ($members | Where-Object {$_ -notmatch "^(result/$name/[a-zA-Z0-9_./-]*|logs/$name\.log|code/train_full\.py|run\.sh)$" -or $_.Contains('..')})){throw 'Archive layout mismatch'}
            New-Item -ItemType Directory -Path $name -Force | Out-Null
            & tar.exe -xf "$name.part" -C $name
            if($LASTEXITCODE -ne 0){throw "Unpack failed for $name"}
            $run=Get-ChildItem -Path "$name/result/$name" -Directory | Sort-Object Name -Descending | Select-Object -First 1
            $h=Get-Content -LiteralPath "$($run.FullName)/$name/history.json" -Encoding UTF8 -Raw | ConvertFrom-Json
            if($h.Count -ne 50 -or !(Test-Path "$($run.FullName)/summary.json") -or !(Test-Path "$($run.FullName)/$name/best.pt") -or !(Test-Path "$($run.FullName)/$name/last.pt")){throw "Incomplete output for $name"}
            & "$HOME/miniconda3/envs/pytorch_learning/python.exe" .\verify_download.py $name
            if($LASTEXITCODE -ne 0){throw "Content mismatch for $name"}
            Set-Content -LiteralPath "$name.complete" -Value $line -Encoding ASCII

            Write-RunLog "Verified $name, 50 epochs and final evaluation"
        }
        if(@($models | Where-Object {Test-Path "$_.complete"}).Count -eq 3){
            $hashes=@()
            foreach($name in $models){
                $digest=(Get-Content "$name.complete" -First 1).Substring(0,64)
                if($digest -notmatch '^[a-f0-9]{64}$' -or (Get-FileHash -LiteralPath "$name.part").Hash -ne $digest){throw "Local archive mismatch: $name"}
                & "$HOME/miniconda3/envs/pytorch_learning/python.exe" .\verify_download.py $name
                if($LASTEXITCODE -ne 0){throw "Local file verification failed: $name"}
                $hashes+=$digest
            }
            Write-RunLog 'All models verified locally. Checking remote completion before cleanup.'
            $env:CASIA_LOGIN=$login
            $result=@(Get-Content -Raw -Encoding UTF8 .\cleanup.py | & ssh.exe @opts -p 2013 $remote "python3 - $($hashes -join ' ')")
            Remove-Item Env:CASIA_LOGIN
            if($LASTEXITCODE -ne 0 -or $result[-1] -notin @('REMOVED_VERIFIED_RUN','ALREADY_ABSENT')){throw 'Remote cleanup deferred'}
            Write-RunLog "All results transferred. Remote cleanup: $($result[-1])"
            foreach($name in $models){Remove-Item -LiteralPath "$name.part"}
            break
        }
    }catch{Write-RunLog $_.Exception.Message}
    Start-Sleep -Seconds 180
}
Remove-Item -LiteralPath $ask -ErrorAction SilentlyContinue

