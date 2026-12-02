# Final K3 energy-aware replay

The ASPLOS physical route build writes time-resolved sunlight intervals alongside its link frames. The energy input binds that illumination to the same UTC epoch, ordered Cell membership, and H200 power profiles. It stores the source hashes for the deployment, Cell geometry, and illumination.

```bash
python replay/k3_energy_profile.py \
  --scenario "$SCENARIO" --compute-physical "$COMPUTE_PHYSICAL" \
  --sunlight "$OFFLINE/sunlight.json" --paper-profile constrained \
  --output "$RESULT/energy.json" --initial-soc 0.8
```

The paper's standard profile uses a 2 kWh battery and a 6 kW array per satellite. Its constrained profile uses 0.5 kWh and 1.5 kW. Runtime separately applies charge efficiency to the solar surplus and discharge efficiency to standby deficits and bus-side compute/link energy. The energy calculation stops at each eclipse, power-start, or power-stop boundary and clamps the battery to its physical capacity. The forecast starts from the chosen workload's deployment history. Before observing the first request, it includes solar and standby from the profile's time origin. Work from before the replay window is absent unless supplied by that replay.

Compute energy uses the archived Kimi-K3 FLOP demand proxy, split 47/93 and 46/93 by the two PP stages. The H200 energy coefficient, link energy coefficient, and default efficiencies are from the 9.5 OrbitServe runtime archive. The default 630 W standby uses 50 W platform, 20 W communication and 70 W per H200 across eight GPUs. The CLI exposes initial SOC and efficiencies. Select the score's weights and SOC threshold separately at replay time. These experiment inputs are recorded with their provenance.

An accepted upload and each actual output transfer debit physical hops for the modeled compute-satellite endpoints. At each real native K3 batch launch the estimator commits scheduled K3 token work and the model's PP hidden/residual payload. It places the PP demand between stages over the estimated communication time. Relays have no compute-cell battery profile, so relay activity is outside this SOC score. Intra-satellite TP time is included in the Final service quote, and the link energy proxy applies to external hops and the inter-satellite PP transfer.

Each candidate reuses the Final K3 service estimator for its uncached input and requested output and estimates queue wait from current execution and prior assignments. Projected energy includes already-launched work, the candidate's uplink and its projected compute/PP. Unlaunched concurrent work affects the estimated queue wait. Actual downlink transfer costs enter the committed ledger when execution produces them. The score is the lower of the two participating satellites' minimum SOC during the candidate execution interval. Tentative work never changes consumed SOC.

Run `python replay/k3_energy_check.py` to check solar charging, eclipse discharge, route-energy accounting, min-SOC boundaries, and rejected-candidate isolation.
