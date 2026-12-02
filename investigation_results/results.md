# Investigation results

## Investigation 1: cooldown time vs Stirling drive and Peltier current

Holding a fixed Peltier current during cooldown never shortens it: even +1 A is at best 1% slower than Peltier off, and in 11 of 16 runs at +2 A / +4 A the detector never reaches 125 K within 3 h. At warm temperatures the Peltier's Joule heat (I^2 R) and poor COP load the cold tip more than the heat it lifts from the detector. A faster Stirling drive both shortens the cooldown and lowers total energy (31 kJ at u = 0.3 vs 17 kJ at u = 1.0), because parasitic loads act for less time; the price is peak electrical power.

Worst energy-balance error over this study's runs: 1.9e-15

![fig](investigation_1.png)

## Investigation 2: Stirling COP vs cold-tip temperature and regenerator effectiveness

With eps = 1 the cycle equals Carnot exactly. Regenerator ineffectiveness steals cooling in proportion to (Th - Tc), so the penalty grows at low temperature; with eps = 0.90 the cooler gives no net cooling below about 50 K. (Mechanical efficiency and electronics overhead excluded here.)

Worst energy-balance error over this study's runs: 0.0e+00

![fig](investigation_2.png)

## Investigation 3: hybrid vs Stirling-only at fixed temperature

Holding 120 K with the Stirling alone needs u = 0.259 (3.9 W). The orbit swing is small (0.17 K peak-to-peak) and the Peltier trim at the same drive cuts it to 0.04 K, but it does nothing for the 2 W burst (peak 136.5 K vs 136.6 K): at this drive the tip is already at its limit. Raising the Stirling drive is what buys burst margin (peak 128.2 K at u = 0.4, 122.1 K at u = 0.6) and tightens the orbit swing to 0.012 K, at 6.4 W and 10.3 W. The Peltier is a precision-regulation device; the Stirling's capacity sets efficiency and disturbance headroom.

Worst energy-balance error over this study's runs: 1.3e-15

![fig](investigation_3.png)

## Investigation 4: radiator environment (sun/eclipse) vs required power

Holding 120 K needs 1.9 W in eclipse and 6.0 W with a 60 W environmental load (A = 0.12 m^2): a hotter radiator raises the temperature lift Th - Tc, increasing work per unit cooling. A larger radiator lowers Th and the power penalty.

Worst energy-balance error over this study's runs: 0.0e+00

![fig](investigation_4.png)

## Investigation 5: controller gains and vibration-free window

Peak burst deviation falls with both gains, from 3.91 K (Kp = 0.05, Ki = 0.0005) to 0.73 K (Kp = 1.6, Ki = 0.008); the Peltier current never saturated in the tested range (max 0% of time). Recovery time is set mainly by Ki: about 10 min at Ki = 0.008 versus 19 min at Ki = 0.002 (runs that had not settled are capped at the window length). In the vibration-free window the quiet time rises about 5.9 s per kelvin of pre-chill. Switching the Peltier off during the window lengthens it by 3 to 27 s because its Joule heat warms the tip.

Worst energy-balance error over this study's runs: 8.1e-15

![fig](investigation_5.png)


**Worst-case energy-balance error over all investigation runs: 8.1e-15** (76 simulations)
