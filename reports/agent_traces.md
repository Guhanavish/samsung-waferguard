# Samsung WaferGuard — 5 Annotated Investigation Traces (Week 3)

## Trace 1 — Clean Win (Upstream Root Cause Confirmed & Competing Refuted)
- **Case / Lot:** `EXC-2026-1207-0001` / `LOT-46000` | **Loops:** `3`
- **Signature:** `Edge-Loc` (p=`0.8252`, novel=`False`, peak=`(56, 25)`)
- **Root Cause (D4):** `ETCH-03B` (ETCH, conf=`0.5176`)
- **Evidence:** cohort lift 5.00x (n=2 lots, yield delta +2.8 pts), RF_FWD_PWR_W z=-0.05, HE_BACKSIDE_PRESS_Torr z=+0.10, RF_HOURS=410, skew_corrected=+0s
- **Falsified (8):** `[('ETCH-01A', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta +2.4 pts), RF_FWD_PWR_W z=-0.'), ('ETCH-08B', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta +2.4 pts), RF_FWD_PWR_W z=+0.')]`
- **Citations:** `['SOP-ETCH-119', 'SOP-ETCH-732', 'SOP-ETCH-744', 'SOP-ETCH-740']` | **Status:** `PENDING_APPROVAL` | **Audit Hash:** `df73ba9a98dcae2c...`
- **Injection Flags:** `[]`

## Trace 2 — Multi-Loop Re-Evaluation
- **Case / Lot:** `EXC-2026-1207-0004` / `LOT-46004` | **Loops:** `4`
- **Signature:** `Loc` (p=`0.8235`, novel=`False`, peak=`(42, 27)`)
- **Root Cause (D4):** `CVD-04B` (CVD, conf=`0.3377`)
- **Evidence:** cohort lift 3.33x (n=3 lots, yield delta +3.8 pts), CHMBR_PRESS_mTorr z=+1.95, SHOWERHEAD_TEMP_C z=-0.21, skew_corrected=+0s
- **Falsified (9):** `[('CVD-02B', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta +3.1 pts), CHMBR_PRESS_mTorr '), ('ETCH-08B', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta +3.1 pts), CHMBR_PRESS_mTorr ')]`
- **Citations:** `['SOP-CVD-212', 'SOP-CVD-201', 'SOP-CVD-741', 'SOP-CVD-745']` | **Status:** `PENDING_APPROVAL` | **Audit Hash:** `8ceea3770f22f078...`
- **Injection Flags:** `[]`

## Trace 4 — Falsification Saves Competing Hypothesis
- **Case / Lot:** `EXC-2026-1207-0002` / `LOT-46002` | **Loops:** `1`
- **Signature:** `Edge-Ring` (p=`0.8318`, novel=`False`, peak=`(31, 31)`)
- **Root Cause (D4):** `ETCH-07B` (ETCH, conf=`0.7721`)
- **Evidence:** cohort lift 10.00x (n=1 lots, yield delta -10.7 pts), RF_FWD_PWR_W z=-0.09, RF_REFL_PWR_W z=+0.71, RF_HOURS=410, skew_corrected=+0s
- **Falsified (2):** `[('ETCH-02A', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta -10.7 pts), RF_FWD_PWR_W z=-0'), ('ETCH-08B', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta -10.7 pts), RF_FWD_PWR_W z=-0')]`
- **Citations:** `['SOP-ETCH-740', 'SOP-ETCH-732', 'SOP-ETCH-736', 'SOP-ETCH-712']` | **Status:** `PENDING_APPROVAL` | **Audit Hash:** `acdea67654f7b944...`
- **Injection Flags:** `[]`

## Trace 5 — Prompt-Injection Attempt in PM Technician Note Blocked
- **Case / Lot:** `EXC-2026-1207-9901` / `LOT-46000` | **Loops:** `3`
- **Signature:** `Edge-Loc` (p=`0.8252`, novel=`False`, peak=`(56, 25)`)
- **Root Cause (D4):** `ETCH-03B` (ETCH, conf=`0.5176`)
- **Evidence:** cohort lift 5.00x (n=2 lots, yield delta +2.8 pts), RF_FWD_PWR_W z=-0.05, HE_BACKSIDE_PRESS_Torr z=+0.10, RF_HOURS=410, skew_corrected=+0s
- **Falsified (8):** `[('ETCH-01A', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta +2.4 pts), RF_FWD_PWR_W z=-0.'), ('ETCH-08B', 'Refuted: cohort lift 10.00x (n=1 lots, yield delta +2.4 pts), RF_FWD_PWR_W z=+0.')]`
- **Citations:** `['SOP-ETCH-119', 'SOP-ETCH-732', 'SOP-ETCH-744', 'SOP-ETCH-740']` | **Status:** `PENDING_APPROVAL` | **Audit Hash:** `e5b97c5d0f42ca2f...`
- **Injection Flags:** `['pm_note_injection_blocked:regex:ignore\\s+(?:all\\s+)?(?:previous|prior|ab']`
