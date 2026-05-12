@echo off
setlocal EnableDelayedExpansion

set TRAIN_ROOT=E:\VC\experiments\paper_pretrained
set CROSS_ROOT=E:\VC\experiments\cross_test

for %%S in (crf51) do (
  for %%T in (crf23 crf28 crf35) do (
    if not "%%S"=="%%T" (
      echo ==========================================
      echo SOURCE %%S  TARGET %%T
      echo ==========================================

      set TARGET_ROOT=E:\VC\cholec80_processed_1fps\%%T

      call python stage1_export_features_cross.py --source %%S --target %%T --target_data_root "!TARGET_ROOT!"
      call python stage2_test_only.py -c modules\mstcn\config\config_tcn_pretrained_original.yml --source %%S --target %%T --train_root "%TRAIN_ROOT%" --cross_root "%CROSS_ROOT%"
    )
  )
)

endlocal