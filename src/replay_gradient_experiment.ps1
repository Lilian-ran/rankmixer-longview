param([ValidateSet('rank','mlp','evaluate')][string]$Lane, [string]$Python = 'python')
$ErrorActionPreference='Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Stage([string[]]$Arguments){
    $Arguments[0] = Join-Path $PSScriptRoot $Arguments[0]
    & $Python -B @Arguments
    if($LASTEXITCODE -ne 0){throw "Experiment stopped with exit code $LASTEXITCODE for $Arguments"}
}

function Wait-ExistingTraining([string]$Folder){
    # Allow a running trainer to finish, or recover its last complete epoch after a stall.
    while(Test-Path "$Folder/gradients.jsonl"){
        if(Test-Path "$Folder/model.pt"){return}
        $age=[datetime]::Now-(Get-Item "$Folder/gradients.jsonl").LastWriteTime
        if($age.TotalMinutes -ge 4){return}
        Start-Sleep -Seconds 15
    }
}

function Train-Core([string]$Name,[int]$Seed,[string[]]$Flags){
    $dir="runs/1k_grad_${Name}_$Seed"
    Wait-ExistingTraining $dir
    if(Test-Path "$dir/model.pt"){return}
    Invoke-Stage (@('train_1k_comparison.py','runs/1k_cache',$dir,'--method','stca','--split-watch-feedback','--threads','3','--gradients','--seed',"$Seed") + $Flags)
}

if($Lane -eq 'rank'){
    Train-Core 'base' 42 @()
    Train-Core 'recent' 42 @('--timing','interest')
    Train-Core 'metadata' 42 @('--timing','interest','--candidate-metadata')
}
if($Lane -eq 'mlp'){
    foreach($seed in 42,2026){
        Train-Core 'mlp' $seed @('--timing','interest','--candidate-metadata','--backbone','mlp')
    }
}
if($Lane -eq 'evaluate'){
    foreach($seed in 42,2026){
        while(-not(Test-Path "runs/1k_grad_mlp_$seed/model.pt")){Start-Sleep -Seconds 15}
        foreach($arm in 'rank','mlp'){
            $head="runs/1k_gradient_review/gate_${arm}_$seed"
            while((Test-Path "$head.jsonl") -and -not(Test-Path "$head.pt") -and (([datetime]::Now-(Get-Item "$head.jsonl").LastWriteTime).TotalMinutes -lt 3)){Start-Sleep -Seconds 10}
            if(-not(Test-Path "$head.pt")){Invoke-Stage @('compare_mlp_gradients.py','fit','--seed',"$seed",'--arm',$arm)}
        }
        if(-not(Test-Path "runs/1k_gradient_review/later_$seed.json")){Invoke-Stage @('compare_mlp_gradients.py','evaluate','--seed',"$seed")}
    }
}
