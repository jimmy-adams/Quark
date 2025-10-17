param(
    [string]$ConfigFile = ".\regression_cfg.yaml",
    [string]$RunDir = "."
)

# ------------------------------
# Helper functions
# ------------------------------

# Function to parse a simple YAML file without external tools
function Parse-Yaml {
    param([string]$YamlPath)
    $yamlContent = Get-Content $YamlPath -Raw
    $yamlContent = $yamlContent -replace "`r`n","`n"

    $cfgs = @{}
    $currentKey = ""
    $currentSubKey = ""
    $currentList = @()

    foreach ($line in $yamlContent -split "`n") {
        if ($line -match "^\s*([^\s:]+):\s*(.*)$") {
            $key = $matches[1]
            $value = $matches[2]

            if ($line -match "^\S") {  # New configuration section
                if ($currentKey -ne "") {
                    $cfgs[$currentKey] = $currentCfg
                }
                $currentKey = $key
                $currentCfg = @{}
            }

            if ($value -ne "") {
                $currentCfg[$key] = $value
            } else {
                $currentSubKey = $key
                $currentCfg[$currentSubKey] = @()
            }
        } elseif ($line -match "^\s*-\s*(.*)$") {
            $item = $matches[1]
            if ($currentSubKey -ne "") {
                $currentCfg[$currentSubKey] += $item
            }
        }
    }
    if ($currentKey -ne "") {
        $cfgs[$currentKey] = $currentCfg
    }
    return $cfgs
}

# Mock function for needs_no_trust_remote_code
function Needs-NoTrustRemoteCode {
    param([string]$model)
    return $false  # Modify according to your actual condition
}

# Mock function for needs_multi_gpu
function Needs-MultiGpu {
    param([string]$model)
    return $true  # Default to use multi-GPU
}

# Function to run a command and log its output with timing
function Run-Model {
    param(
        [string]$Cmd,
        [string]$Model,
        [string]$Cfg,
        [string]$Stage,
        [string]$Device = "gpu"
    )
    $logDir = Join-Path $RunDir "logs"
    if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Path $logDir }

    $logFile = if ($Stage -eq "quant") { "$logDir\$Model`_$Cfg.log" } else { "$logDir\$Model`_$Cfg`_$Stage.log" }

    if ($Device -eq "cpu") {
        $logFile = $logFile -replace "\.log$","_cpu.log"
        $Cmd = "$Cmd --device cpu"
    }

    Write-Output ">>> Running: $Cmd"
    $start = Get-Date
    Invoke-Expression "$Cmd *> $logFile"
    $duration = (Get-Date) - $start
    Write-Output "Time elapsed: $($duration.ToString()) | Log: $logFile"
}

# Function to clean output directories
function Clean-Dirs {
    param([string[]]$dirs)
    foreach ($d in $dirs) {
        if (Test-Path $d) { Remove-Item -Recurse -Force $d }
    }
}

# ------------------------------
# Main loop
# ------------------------------

$cfgs = Parse-Yaml -YamlPath $ConfigFile

foreach ($cfgName in $cfgs.Keys) {
    $cfg = $cfgs[$cfgName]
    $scriptPath = Join-Path $RunDir $cfg["script_path"]
    $baseParams = $cfg["base_params"]
    $exportFlag = if ($cfg.ContainsKey("export")) { $cfg["export"] } else { "false" }

    Write-Output ">>> Processing cfg: $cfgName"

    if ($exportFlag -eq "true") {

        # Handle HF models
        if ($cfg.ContainsKey("hf_models")) {
            foreach ($model in $cfg["hf_models"]) {
                $modelDir = Join-Path $RunDir "models\$model"
                $outputDir = Join-Path $RunDir "export_hf_format"
                $extraParams = ""
                $importExtraParams = ""

                if (Needs-NoTrustRemoteCode $model) {
                    $extraParams += " --no_trust_remote_code"
                    $importExtraParams += " --no_trust_remote_code"
                }
                if (Needs-MultiGpu $model) {
                    $extraParams += " --multi_gpu"
                    $importExtraParams += " --multi_gpu"
                }

                # HF Export
                $exportCmd = "python $scriptPath --model_dir $modelDir $baseParams --model_export hf_format --output_dir $outputDir $extraParams"
                Run-Model -Cmd $exportCmd -Model $model -Cfg $cfgName -Stage "export_hf"

                # HF Import
                $importCmd = "python $scriptPath --model_dir $modelDir --model_reload --import_file_format hf_format --import_model_dir $outputDir $importExtraParams"
                Run-Model -Cmd $importCmd -Model $model -Cfg $cfgName -Stage "import_hf"
            }
        }

        # Handle ONNX models
        if ($cfg.ContainsKey("onnx_models")) {
            foreach ($model in $cfg["onnx_models"]) {
                $modelDir = Join-Path $RunDir "models\$model"
                $outputDir = Join-Path $RunDir "export_onnx_format"
                $extraParams = ""
                if (Needs-NoTrustRemoteCode $model) { $extraParams += " --no_trust_remote_code" }
                if (Needs-MultiGpu $model) { $extraParams += " --multi_gpu" }

                $exportCmd = "python $scriptPath --model_dir $modelDir $baseParams --model_export onnx --output_dir $outputDir $extraParams"
                Run-Model -Cmd $exportCmd -Model $model -Cfg $cfgName -Stage "export_onnx"
            }
        }

        # Handle GGUF models
        if ($cfg.ContainsKey("gguf_models")) {
            foreach ($model in $cfg["gguf_models"]) {
                $modelDir = Join-Path $RunDir "models\$model"
                $outputDir = Join-Path $RunDir "export_gguf_format"
                $extraParams = ""
                if (Needs-NoTrustRemoteCode $model) { $extraParams += " --no_trust_remote_code" }
                if (Needs-MultiGpu $model) { $extraParams += " --multi_gpu" }

                $exportCmd = "python $scriptPath --model_dir $modelDir $baseParams --model_export gguf --output_dir $outputDir $extraParams"
                Run-Model -Cmd $exportCmd -Model $model -Cfg $cfgName -Stage "export_gguf"
            }
        }

    } else {

        # Handle Quant-only models
        if ($cfg.ContainsKey("quant_models")) {
            foreach ($model in $cfg["quant_models"]) {
                $modelDir = Join-Path $RunDir "models\$model"
                $outputDir = Join-Path $RunDir "outputdir"
                $extraParams = ""
                if (Needs-NoTrustRemoteCode $model) { $extraParams += " --no_trust_remote_code" }
                if (Needs-MultiGpu $model) { $extraParams += " --multi_gpu" }

                $cmd = "python $scriptPath --model_dir $modelDir $baseParams --output_dir $outputDir $extraParams"
                Run-Model -Cmd $cmd -Model $model -Cfg $cfgName -Stage "quant"
            }
        } else {
            Write-Error "export is false but no quant_models found for cfg $cfgName"
        }
    }

    # Clean up output directories after each config
    Clean-Dirs -dirs @("export_hf_format","export_onnx_format","export_gguf_format","outputdir")
}

Write-Output ">>> All jobs finished."
