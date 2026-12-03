# Derived subsystem fixtures

The `[[9, 1, 3]]` Bacon-Shor code in its two subsystem forms. These are the
subsystem fixtures with non-empty `syndrome_cregs`; the validator tests load them
through the `bacon_shor_subsystem_*_qecx_dict` fixtures in `tests/conftest.py`.

- `bacon_shor_9_1_3_subsystem_css.qecx`: `subsystem_css` form, with `syndrome_cregs`
  sourced from `gauge_X` and `gauge_Z` (six rows each).
- `bacon_shor_9_1_3_subsystem_stabilizer.qecx`: `subsystem_stabilizer` form, with
  `syndrome_cregs` sourced from `gauge_generators` rows 0-5 (X type) and 6-11 (Z type).

The two files share every circuit fragment and differ only in the code section and the
`syndrome_cregs` sources. The algebraic data matches the Bacon-Shor constructor kwargs
in `tests/model/conftest.py`. Each file carries the derived `H_X` / `H_Z`, or the
stabilizer center, that its form requires.

Validity claim: each file passes the validator with zero findings and is structurally
consumable. Physical correctness under simulation is neither required nor claimed.

## Convention

A 3x3 grid, `qubit_index = 3*row + col`. X gauges are vertical pairs
`X(i,j)X(i+1,j)` and Z gauges horizontal pairs `Z(i,j)Z(i,j+1)`. `X_L = X0X1X2`
(row 0) and `Z_L = Z0Z3Z6` (column 0). [AC07] matches this convention exactly. [Egan21]
uses the transposed grid: its qubit `q` maps to index `3*((q-1) mod 3) + floor((q-1)/3)`.

## Circuit fragments

- `state_preparation.0.column_ghz`: the gauge-fixed `|0>_L` of [AC07] Eq. (5), a
  product of three X-basis cat states, one per column. The gate-level circuit is
  [Egan21] Fig. 2a in fixture coordinates: per column, H on the first qubit and a CNOT
  ladder down the column, then a transversal H layer. It is fault-tolerant because the
  three GHZ triples never entangle with each other.
- `syndrome_measurement.bare_ancilla`: [AC07] Fig. 2(a) for XX gauges and Fig. 2(b) for
  ZZ gauges, with one reused bare ancilla, which [AC07] states suffices. X gauges are
  measured as a block, then Z gauges, following the [Egan21] ordering. Stabilizer
  reconstruction ([AC07] Eq. (4)) is left to the decoder.
- `logical_gates.x.first_row`: `X_L = X0X1X2`, physical X on qubits 0, 1 and 2 ([AC07]).
- `data_measurement.Z.direct`: all nine data qubits measured, following [Egan21]
  Methods, "Error Correction Protocol". The raw `Z_L` is the total parity, and the
  correction convention is recorded in the variant description.

## Sources

- [AC07] Aliferis and Cross, "Subsystem fault tolerance with the Bacon-Shor code,"
  PRL 98, 220502 (2007); arXiv:quant-ph/0610063.
- [Egan21] Egan et al., "Fault-tolerant control of an error-corrected qubit,"
  Nature 598, 281 (2021); arXiv:2009.11482.
