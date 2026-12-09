"""
impeller_generator.py - size a centrifugal impeller from performance targets
and build it in CATIA V5 with pycatia.

    python impeller_generator.py

Answer the prompts in the terminal; press Enter to keep the value in [brackets].
Each run:
  1. Machine: fan / blower (air, pressure rise in Pa) or compressor (air,
     pressure ratio).
  2. Duty: flow, pressure, speed, number of blades, splitters.
  3. The script sizes the impeller and prints dimensions, blade angles and
     design checks.
  4. You can change any dimension or angle; performance is recalculated.
  5. It builds the model in CATIA and can save the CATPart plus a report.

Method: 1D mean-line preliminary sizing (textbook first design pass).
  * Work input  fan:        dh0 = dp / (rho * eta)
                compressor: dh0 = cp * T01 * (PR^((k-1)/k) - 1) / eta
  * Outlet: Wiesner slip factor  sigma = 1 - sqrt(cos b2) / Z^0.7  (with its
    radius-ratio limit), chosen absolute outlet flow angle a2 and backsweep b2:
        phi2 = sigma / (tan a2 + tan b2),   psi = phi2 * tan a2,   U2 = sqrt(dh0 / psi)
  * Inlet: shroud diameter picked for the lowest relative velocity (Mach number)
    at the shroud; hub diameter from the hub/tip ratio or the shaft bore.
  * Outlet width b2 from continuity, with blade and boundary-layer blockage.
  * Axial length: shroud turns through about a quarter circle,
    Lz = b2 + 1.2 * (r2 - r1tip).
  * Blade angles: inlet = relative flow angle (zero incidence); outlet = backsweep.
    The blade shape (wrap angle along the flow path) is built from these angles.
Confirm a final design with CFD and tests before making parts.

Requirements: CATIA V5 running, `pip install -U pycatia`. Only the build step
needs CATIA; the calculation runs anywhere.
"""

import math
import os
from dataclasses import dataclass, replace

# =========================================================================== #
# Constants
# =========================================================================== #
GAMMA = 1.4                      # air
R_AIR = 287.05                   # J/(kg K)
CP = GAMMA * R_AIR / (GAMMA - 1)
ETA_IMPELLER = 0.90              # impeller-only efficiency, for outlet density (compressor)
BLOCKAGE_INLET = 0.02            # boundary-layer blockage at the eye (blades added separately)
BLOCKAGE_OUTLET = 0.05           # boundary-layer blockage at the outlet (blades added separately)
AXIAL_LENGTH_FACTOR = 1.2        # Lz = b2 + factor * (r2 - r1tip)
N_BLADE_POINTS = 15              # points per blade curve sent to CATIA
N_SPLITTER_POINTS = 11
N_RIBS = 4                       # ribs under a shell-style hub

DEFAULTS = {
    "compressor": dict(speed=70000.0, mdot=0.25, pr=2.2, t01=15.0, p01=101.325, eta=0.78,
                       blades=8, splitters=True, backsweep=35.0, alpha2=65.0, hub_tip=0.40),
    "fan": dict(speed=12000.0, flow=250.0, dp=3000.0, rho=1.2, eta=0.75,
                blades=12, splitters=False, backsweep=45.0, alpha2=65.0, hub_tip=0.35),
}


class DesignError(Exception):
    """The inputs cannot give a sensible impeller; the message says why."""


# =========================================================================== #
# Data
# =========================================================================== #
@dataclass
class Duty:
    machine: str               # "fan" or "compressor"
    speed: float               # rpm
    eta: float                 # fan: total efficiency; compressor: isentropic (total-total)
    flow: float = 0.0          # fan: volume flow, m3/h
    dp: float = 0.0            # fan: total pressure rise, Pa
    rho: float = 1.2           # fan: air density, kg/m3
    mdot: float = 0.0          # compressor: mass flow, kg/s
    pr: float = 0.0            # compressor: total pressure ratio
    t01: float = 15.0          # compressor: inlet total temperature, deg C
    p01: float = 101.325       # compressor: inlet total pressure, kPa


@dataclass
class Choices:
    blades: int                # main blades
    splitters: bool
    backsweep: float           # outlet blade angle from radial, deg
    alpha2: float              # absolute outlet flow angle from radial, deg
    hub_tip: float             # inlet hub / tip diameter ratio
    splitter_len: float = 0.65 # splitter length as a fraction of the main blade
    blade_t: float = 0.0       # mm, 0 = automatic
    bore_d: float = 0.0        # mm, 0 = automatic
    hub_style: str = "solid"   # "solid" or "shell"


@dataclass
class Dimensions:              # everything in mm and degrees
    blades: int
    d2: float                  # outlet diameter
    b2: float                  # outlet width (blade height at outlet)
    d1t: float                 # inlet tip (shroud) diameter
    d1h: float                 # inlet hub diameter
    lz: float                  # axial length, outlet hub to inlet plane
    beta1h: float              # blade inlet angle at hub, from axial
    beta1t: float              # blade inlet angle at tip, from axial
    beta2: float               # blade outlet angle (backsweep), from radial
    blade_t: float             # blade thickness
    hub_t: float               # hub skin thickness
    back_t: float              # back plate thickness (solid hub)
    bore_d: float              # shaft bore diameter
    wall: float                # minimum wall around the bore


# =========================================================================== #
# Terminal input
# =========================================================================== #
def _fmt(value):
    if isinstance(value, bool):
        return "y" if value else "n"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def _input(prompt):
    try:
        return input(prompt).strip()
    except EOFError:            # input piped from a file ran out: take defaults
        return ""


def ask_float(label, default, unit="", lo=None, hi=None):
    suffix = f" {unit}" if unit else ""
    while True:
        raw = _input(f"  {label} [{_fmt(default)}]{suffix}: ")
        if raw == "":
            return default
        try:
            value = float(raw)
        except ValueError:
            print("    Please type a number, or press Enter to keep the default.")
            continue
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            low = "-inf" if lo is None else _fmt(lo)
            high = "inf" if hi is None else _fmt(hi)
            print(f"    Please enter a value between {low} and {high}.")
            continue
        return value


def ask_int(label, default, lo=None, hi=None):
    while True:
        value = ask_float(label, default, "", lo, hi)
        if float(value).is_integer():
            return int(value)
        print("    Please enter a whole number.")


def ask_yes(label, default):
    while True:
        raw = _input(f"  {label} (y/n) [{_fmt(default)}]: ").lower()
        if raw == "":
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("    Please answer y or n.")


def ask_choice(label, options, default):
    """options: list of (key, text). Returns the chosen key."""
    menu = ", ".join(f"{i} = {text}" for i, (_, text) in enumerate(options, 1))
    keys = [k for k, _ in options]
    default_index = keys.index(default) + 1
    while True:
        raw = _input(f"  {label} ({menu}) [{default_index}]: ")
        if raw == "":
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return keys[int(raw) - 1]
        print(f"    Please enter a number from 1 to {len(options)}.")


# =========================================================================== #
# Aerodynamics
# =========================================================================== #
def slip_factor(z, beta2, eps):
    """Wiesner slip factor. beta2 from radial (rad), eps = r1rms / r2."""
    sigma = 1 - math.sqrt(math.cos(beta2)) / z ** 0.7
    eps_limit = math.exp(-8.16 * math.cos(beta2) / z)
    if eps > eps_limit:
        sigma *= 1 - ((eps - eps_limit) / (1 - eps_limit)) ** 3
    return sigma


def inlet_totals(duty):
    """Return (rho01, mass flow, ideal specific work dh_is)."""
    if duty.machine == "fan":
        rho01 = duty.rho
        mdot = rho01 * duty.flow / 3600.0
        dh_is = duty.dp / rho01
    else:
        t01 = duty.t01 + 273.15
        p01 = duty.p01 * 1000.0
        rho01 = p01 / (R_AIR * t01)
        mdot = duty.mdot
        dh_is = CP * t01 * (duty.pr ** ((GAMMA - 1) / GAMMA) - 1)
    return rho01, mdot, dh_is


def axial_velocity(duty, mdot, area):
    """Velocity at the eye for an effective flow area (m2) -> (c, rho, T) or None if choked."""
    if duty.machine == "fan":
        return mdot / (duty.rho * area), duty.rho, None
    t01 = duty.t01 + 273.15
    rho01 = duty.p01 * 1000.0 / (R_AIR * t01)

    def state(c):
        t = t01 - c * c / (2 * CP)
        return rho01 * (t / t01) ** (1 / (GAMMA - 1)), t

    c_sonic = math.sqrt(2 * GAMMA * R_AIR * t01 / (GAMMA + 1))
    if state(c_sonic)[0] * c_sonic * area < mdot:
        return None                                   # choked: area too small
    lo, hi = 0.0, c_sonic
    for _ in range(80):                               # subsonic branch, mass flux rises with c
        mid = 0.5 * (lo + hi)
        if state(mid)[0] * mid * area < mdot:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    rho, t = state(c)
    return c, rho, t


def inlet_flow(duty, mdot, omega, d1t, d1h, z_main, t_blade):
    """Velocity triangle at the eye (SI units). None if the eye chokes."""
    area = math.pi / 4 * (d1t ** 2 - d1h ** 2)
    r_rms = math.sqrt((d1t ** 2 + d1h ** 2) / 8)
    blockage = BLOCKAGE_INLET
    for _ in range(8):
        sol = axial_velocity(duty, mdot, area * (1 - blockage))
        if sol is None:
            return None
        c1, rho1, t1 = sol
        beta_rms = math.atan(omega * r_rms / c1)
        blockage = BLOCKAGE_INLET + z_main * t_blade / (2 * math.pi * r_rms * math.cos(beta_rms))
        if blockage > 0.5:
            return None
    u1t, u1h = omega * d1t / 2, omega * d1h / 2
    w1t = math.hypot(c1, u1t)
    return dict(c1=c1, rho1=rho1, t1=t1, u1t=u1t, u1h=u1h, w1t=w1t, r_rms=r_rms,
                blockage=blockage,
                beta1t=math.degrees(math.atan(u1t / c1)),
                beta1h=math.degrees(math.atan(u1h / c1)),
                beta1rms=math.degrees(beta_rms),
                m1rel=None if t1 is None else w1t / math.sqrt(GAMMA * R_AIR * t1))


def best_inlet(duty, mdot, omega, d2, hub_tip, d1h_min, z_main, t_blade):
    """Scan the eye diameter; keep the one with the lowest shroud relative velocity."""
    best = None
    steps = 600
    for k in range(steps + 1):
        d1t = d2 * (0.15 + 0.75 * k / steps)          # 0.15 ... 0.90 * D2
        d1h = max(hub_tip * d1t, d1h_min)
        if d1h >= 0.92 * d1t:
            continue
        flow = inlet_flow(duty, mdot, omega, d1t, d1h, z_main, t_blade)
        if flow is None:
            continue
        metric = flow["w1t"] if flow["m1rel"] is None else flow["m1rel"]
        if best is None or metric < best[0]:
            best = (metric, d1t, d1h, flow, k == steps)
    return best


def outlet_density(duty, dh0, cm2, ct2):
    if duty.machine == "fan":
        return duty.rho, None
    t01 = duty.t01 + 273.15
    p01 = duty.p01 * 1000.0
    t02 = t01 + dh0 / CP
    p02 = p01 * (1 + ETA_IMPELLER * dh0 / (CP * t01)) ** (GAMMA / (GAMMA - 1))
    c2 = math.hypot(cm2, ct2)
    t2 = t02 - c2 * c2 / (2 * CP)
    p2 = p02 * (t2 / t02) ** (GAMMA / (GAMMA - 1))
    return p2 / (R_AIR * t2), c2 / math.sqrt(GAMMA * R_AIR * t2)


def auto_sizes(d2_mm):
    """Blade/hub thicknesses, bore and wall scaled with the outlet diameter (mm)."""
    return dict(blade_t=round(max(0.8, 0.012 * d2_mm), 1),
                hub_t=round(max(1.0, 0.015 * d2_mm), 1),
                back_t=round(max(2.0, 0.03 * d2_mm), 1),
                bore_d=round(max(3.0, 0.10 * d2_mm) * 2) / 2,
                wall=round(max(2.0, 0.03 * d2_mm), 1))


def size_impeller(duty, ch):
    """Performance targets + design choices -> Dimensions (mm, deg)."""
    _, mdot, dh_is = inlet_totals(duty)
    dh0 = dh_is / duty.eta
    omega = duty.speed * math.pi / 30
    z_exit = ch.blades * (2 if ch.splitters else 1)
    b2r, a2r = math.radians(ch.backsweep), math.radians(ch.alpha2)

    eps = 0.4
    for _ in range(50):                                # slip depends on the eye size
        sigma = slip_factor(z_exit, b2r, eps)
        phi2 = sigma / (math.tan(a2r) + math.tan(b2r))
        psi = phi2 * math.tan(a2r)
        u2 = math.sqrt(dh0 / psi)
        d2 = 2 * u2 / omega
        auto = auto_sizes(d2 * 1000)
        t_blade = (ch.blade_t or auto["blade_t"]) / 1000
        bore = (ch.bore_d or auto["bore_d"]) / 1000
        d1h_min = bore + 2 * auto["wall"] / 1000
        best = best_inlet(duty, mdot, omega, d2, ch.hub_tip, d1h_min, ch.blades, t_blade)
        if best is None:
            raise DesignError("No eye size can pass this flow at this speed (the inlet chokes). "
                              "Lower the speed (gives a bigger wheel) or lower the flow.")
        _, d1t, d1h, flow, at_limit = best
        new_eps = flow["r_rms"] / (d2 / 2)
        if abs(new_eps - eps) < 1e-9:
            break
        eps = new_eps

    cm2, ct2 = phi2 * u2, psi * u2
    rho2 = outlet_density(duty, dh0, cm2, ct2)[0]
    blockage2 = BLOCKAGE_OUTLET + z_exit * t_blade / (math.pi * d2 * math.cos(b2r))
    b2 = mdot / (rho2 * cm2 * math.pi * d2 * (1 - blockage2))
    lz = b2 + AXIAL_LENGTH_FACTOR * (d2 - d1t) / 2

    notes = []
    if at_limit:
        notes.append("The eye wants to be larger than 0.9 x D2: the flow is too large for this "
                     "speed and pressure (mixed-flow territory). Lower the speed or the flow.")
    if d1h > ch.hub_tip * d1t + 1e-9:
        notes.append("Inlet hub diameter set by the shaft bore + wall, not by the hub/tip ratio.")

    dims = Dimensions(
        blades=ch.blades,
        d2=round(d2 * 1000, 1), b2=round(b2 * 1000, 1),
        d1t=round(d1t * 1000, 1), d1h=round(d1h * 1000, 1), lz=round(lz * 1000, 1),
        beta1h=round(flow["beta1h"], 1), beta1t=round(flow["beta1t"], 1),
        beta2=ch.backsweep,
        blade_t=ch.blade_t or auto["blade_t"], hub_t=auto["hub_t"], back_t=auto["back_t"],
        bore_d=ch.bore_d or auto["bore_d"], wall=auto["wall"])
    return dims, notes


def evaluate(duty, ch, dims):
    """Performance and velocity triangles of a given geometry at the design duty."""
    rho01, mdot, dh_is = inlet_totals(duty)
    omega = duty.speed * math.pi / 30
    z_exit = dims.blades * (2 if ch.splitters else 1)
    d2, b2 = dims.d2 / 1000, dims.b2 / 1000
    d1t, d1h = dims.d1t / 1000, dims.d1h / 1000
    t_blade = dims.blade_t / 1000
    b2r = math.radians(dims.beta2)

    flow = inlet_flow(duty, mdot, omega, d1t, d1h, dims.blades, t_blade)
    if flow is None:
        raise DesignError("The eye chokes with these inlet diameters. Make D1 tip larger "
                          "or D1 hub smaller.")
    u2 = omega * d2 / 2
    sigma = slip_factor(z_exit, b2r, flow["r_rms"] / (d2 / 2))
    blockage2 = BLOCKAGE_OUTLET + z_exit * t_blade / (math.pi * d2 * math.cos(b2r))
    rho2, m2 = rho01, None
    for _ in range(100):
        cm2 = mdot / (rho2 * math.pi * d2 * b2 * (1 - blockage2))
        ct2 = sigma * u2 - cm2 * math.tan(b2r)
        dh0 = u2 * ct2
        if dh0 <= 0:
            raise DesignError("With these dimensions the impeller does no work (outlet too "
                              "narrow or backsweep too large).")
        new_rho2, m2 = outlet_density(duty, dh0, cm2, ct2)
        if abs(new_rho2 - rho2) < 1e-10:
            break
        rho2 = new_rho2

    if duty.machine == "fan":
        achieved = duty.rho * duty.eta * dh0                       # Pa
        target = duty.dp
    else:
        t01 = duty.t01 + 273.15
        achieved = (1 + duty.eta * dh0 / (CP * t01)) ** (GAMMA / (GAMMA - 1))
        target = duty.pr
    w2 = math.hypot(cm2, u2 - ct2)
    q1 = mdot / rho01
    return dict(
        achieved=achieved, target=target, u2=u2, dh0=dh0, sigma=sigma,
        phi2=cm2 / u2, psi=ct2 / u2, cm2=cm2, ct2=ct2, w2=w2, m2=m2,
        alpha2=math.degrees(math.atan2(ct2, cm2)),
        flow=flow, de_haller=w2 / flow["w1t"],
        ns=omega * math.sqrt(q1) / dh_is ** 0.75, q1=q1, z_exit=z_exit,
        incidence_h=dims.beta1h - flow["beta1h"], incidence_t=dims.beta1t - flow["beta1t"],
        pfleiderer=pfleiderer(duty, dims, flow))


def pfleiderer(duty, dims, flow):
    """Blade-count guide (CFturbo: k = 6.5-8 compressors, 5-6.5 fans); angles from tangential."""
    k = 7.0 if duty.machine == "compressor" else 6.0
    d1 = 2 * flow["r_rms"] * 1000
    beta1 = 90 - flow["beta1rms"]
    beta2 = 90 - dims.beta2
    return k * (dims.d2 + d1) / (dims.d2 - d1) * math.sin(math.radians((beta1 + beta2) / 2))


# =========================================================================== #
# Report
# =========================================================================== #
def checks(duty, ch, dims, res):
    """(name, value text, typical range text, ok) rows."""
    comp = duty.machine == "compressor"
    rows = []

    def row(name, value, rng, ok):
        rows.append((name, value, rng, ok))

    ns = res["ns"]
    row("Specific speed Ns (dimensionless)", f"{ns:.2f}", "0.4-1.2, best 0.6-0.9", 0.4 <= ns <= 1.2)
    if comp:
        m1 = res["flow"]["m1rel"]
        row("Inlet tip relative Mach", f"{m1:.2f}", "< 0.9 subsonic, < 1.3 max", m1 < 1.3)
        row("Tip speed U2 [m/s]", f"{res['u2']:.0f}", "< 450 aluminium", res["u2"] < 450)
    else:
        row("Tip speed U2 [m/s]", f"{res['u2']:.0f}", "< 100 (check material)", res["u2"] < 100)
    r1 = dims.d1t / dims.d2
    lo, hi = (0.41, 0.65) if comp else (0.45, 0.75)
    row("D1 tip / D2", f"{r1:.2f}", f"{lo:.2f}-{hi:.2f}", lo <= r1 <= hi)
    ht = dims.d1h / dims.d1t
    row("D1 hub / D1 tip", f"{ht:.2f}", "0.30-0.50", 0.3 <= ht <= 0.5 + 1e-9)
    row("W2/W1 tip (de Haller)", f"{res['de_haller']:.2f}", ">= 0.70", res["de_haller"] >= 0.7)
    row("Outlet flow angle alpha2 [deg]", f"{res['alpha2']:.1f}", "63-73", 63 <= res["alpha2"] <= 73)
    bd = dims.b2 / dims.d2
    lo, hi = (0.02, 0.10) if comp else (0.03, 0.25)
    row("b2 / D2", f"{bd:.3f}", f"{lo:.2f}-{hi:.2f}", lo <= bd <= hi)
    ld = dims.lz / dims.d2
    hi = 0.35 if comp else 0.40
    row("Axial length / D2", f"{ld:.2f}", f"0.20-{hi:.2f}", 0.2 <= ld <= hi)
    zp = res["pfleiderer"]
    row("Blades at outlet vs Pfleiderer", f"{res['z_exit']} vs {zp:.0f}", "within +-40 %",
        0.6 * zp <= res["z_exit"] <= 1.4 * zp)
    pitch = math.pi * dims.d1h / dims.blades
    row("Hub inlet blade gap / thickness", f"{pitch / dims.blade_t:.1f}", "> 3", pitch / dims.blade_t > 3)
    return rows


HINTS = {
    "Specific speed Ns (dimensionless)":
        "Ns low: narrow passages and friction losses (raise speed); Ns high: consider mixed flow (lower speed).",
    "Inlet tip relative Mach": "Inlet Mach too high: lower the speed, add inlet pre-swirl or split the flow.",
    "Tip speed U2 [m/s]": "High tip speed: check stresses and material, or use more backsweep/stages.",
    "D1 tip / D2": "Eye size unusual for this machine: adjust speed or hub/tip ratio.",
    "D1 hub / D1 tip": "Hub/tip ratio outside the usual range (shaft bore may be forcing it).",
    "W2/W1 tip (de Haller)":
        "Flow decelerates too much in the passage: try more backsweep, fewer blades or a smaller alpha2.",
    "Outlet flow angle alpha2 [deg]": "Outlet flow angle outside 63-73 deg: change alpha2 or b2.",
    "b2 / D2": "Outlet width unusual: very narrow outlets lose efficiency.",
    "Axial length / D2": "Axial length outside the usual range for this machine.",
    "Blades at outlet vs Pfleiderer": "Blade count far from Pfleiderer's guide: consider changing it.",
    "Hub inlet blade gap / thickness": "Blades crowd at the hub inlet: fewer or thinner blades, or splitters.",
}


def report(duty, ch, dims, res, notes):
    comp = duty.machine == "compressor"
    fl = res["flow"]
    lines = []
    add = lines.append
    add("=" * 72)
    add(f" CENTRIFUGAL {'COMPRESSOR' if comp else 'FAN / BLOWER'} IMPELLER")
    add("=" * 72)
    add("Duty")
    if comp:
        add(f"  Mass flow                {duty.mdot:g} kg/s   (inlet volume {res['q1']:.3f} m3/s)")
        add(f"  Pressure ratio           target {duty.pr:g}   ->  predicted {res['achieved']:.3f}")
        add(f"  Inlet total conditions   {duty.t01:g} C, {duty.p01:g} kPa")
        add(f"  Isentropic efficiency    {duty.eta:g} (estimate)")
    else:
        add(f"  Volume flow              {duty.flow:g} m3/h  ({res['q1']:.4f} m3/s), air {duty.rho:g} kg/m3")
        add(f"  Total pressure rise      target {duty.dp:g} Pa   ->  predicted {res['achieved']:.0f} Pa")
        add(f"  Efficiency               {duty.eta:g} (estimate)")
    add(f"  Speed                    {duty.speed:g} rpm  (turns counter-clockwise seen from the inlet)")
    add("Blades")
    split = f" + {dims.blades} splitters ({ch.splitter_len:.0%} long)" if ch.splitters else ""
    add(f"  Main blades              {dims.blades}{split}")
    add(f"  Hub style                {ch.hub_style}")
    add("Main dimensions [mm]")
    add(f"  D2   outlet diameter          {dims.d2:8.1f}")
    add(f"  b2   outlet width             {dims.b2:8.1f}")
    add(f"  D1t  inlet tip (shroud) dia.  {dims.d1t:8.1f}")
    add(f"  D1h  inlet hub diameter       {dims.d1h:8.1f}")
    add(f"  Lz   axial length             {dims.lz:8.1f}")
    add(f"  Shaft bore diameter           {dims.bore_d:8.1f}")
    add(f"  Blade thickness               {dims.blade_t:8.1f}")
    add("Blade angles [deg]")
    add(f"  Inlet hub / tip (from axial)  {dims.beta1h:5.1f} / {dims.beta1t:5.1f}"
        f"   (flow {fl['beta1h']:.1f} / {fl['beta1t']:.1f}, incidence "
        f"{round(res['incidence_h'], 1) + 0.0:+.1f} / {round(res['incidence_t'], 1) + 0.0:+.1f})")
    add(f"  Outlet backsweep (from radial) {dims.beta2:5.1f}")
    add("Velocities")
    add(f"  Tip speed U2                  {res['u2']:7.1f} m/s")
    add(f"  Eye axial velocity C1         {fl['c1']:7.1f} m/s")
    add(f"  Relative velocity at eye tip  {fl['w1t']:7.1f} m/s"
        + (f"   (Mach {fl['m1rel']:.2f})" if comp else ""))
    add(f"  Outlet: Cm2 {res['cm2']:.1f} m/s, Ctheta2 {res['ct2']:.1f} m/s, "
        f"alpha2 {res['alpha2']:.1f} deg" + (f", Mach {res['m2']:.2f}" if comp else ""))
    add(f"  Slip factor {res['sigma']:.3f}, work coefficient {res['psi']:.3f}, "
        f"flow coefficient {res['phi2']:.3f}")
    add("Checks")
    rows = checks(duty, ch, dims, res)
    for name, value, rng, ok in rows:
        add(f"  {name:34s} {value:>10s}   {rng:26s} {'OK' if ok else 'CHECK'}")
    for name, _, _, ok in rows:
        if not ok:
            add(f"  * {HINTS[name]}")
    for note in notes:
        add(f"  * {note}")
    add("=" * 72)
    return lines


# =========================================================================== #
# Prompts
# =========================================================================== #
def ask_duty():
    print("\nMachine")
    machine = ask_choice("Type", [("fan", "fan / blower"), ("compressor", "compressor")], "compressor")
    d = DEFAULTS[machine]
    print("\nDuty")
    if machine == "compressor":
        duty = Duty(machine=machine,
                    mdot=ask_float("Mass flow", d["mdot"], "kg/s", lo=1e-4),
                    pr=ask_float("Total pressure ratio", d["pr"], "", lo=1.01, hi=8),
                    speed=ask_float("Speed", d["speed"], "rpm", lo=100),
                    t01=ask_float("Inlet total temperature", d["t01"], "C", lo=-80, hi=400),
                    p01=ask_float("Inlet total pressure", d["p01"], "kPa", lo=1),
                    eta=ask_float("Isentropic efficiency (estimate)", d["eta"], "", lo=0.3, hi=0.95))
    else:
        duty = Duty(machine=machine,
                    flow=ask_float("Volume flow", d["flow"], "m3/h", lo=0.01),
                    dp=ask_float("Total pressure rise", d["dp"], "Pa", lo=1),
                    speed=ask_float("Speed", d["speed"], "rpm", lo=100),
                    rho=ask_float("Air density", d["rho"], "kg/m3", lo=0.1, hi=5),
                    eta=ask_float("Total efficiency (estimate)", d["eta"], "", lo=0.3, hi=0.95))
    return duty


def ask_choices(machine):
    d = DEFAULTS[machine]
    print("\nBlades")
    blades = ask_int("Number of main blades", d["blades"], lo=3, hi=40)
    splitters = ask_yes("Add splitter blades between them?", d["splitters"])
    ch = Choices(blades=blades, splitters=splitters, backsweep=d["backsweep"],
                 alpha2=d["alpha2"], hub_tip=d["hub_tip"])
    if ask_yes("Change advanced design choices?", False):
        ch.backsweep = ask_float("Outlet blade backsweep, from radial", ch.backsweep, "deg", lo=0, hi=65)
        ch.alpha2 = ask_float("Outlet absolute flow angle, from radial", ch.alpha2, "deg", lo=45, hi=80)
        ch.hub_tip = ask_float("Inlet hub/tip diameter ratio", ch.hub_tip, "", lo=0.1, hi=0.7)
        if ch.splitters:
            ch.splitter_len = ask_float("Splitter length, fraction of main blade", ch.splitter_len,
                                        "", lo=0.3, hi=0.9)
        ch.blade_t = ask_float("Blade thickness (0 = automatic)", ch.blade_t, "mm", lo=0)
        ch.bore_d = ask_float("Shaft bore diameter (0 = automatic)", ch.bore_d, "mm", lo=0)
        ch.hub_style = ask_choice("Hub", [("solid", "solid"), ("shell", "light shell with ribs")],
                                  ch.hub_style)
    return ch


def ask_overrides(duty, ch, dims):
    """Let the user change dimensions; inlet blade angles follow the new flow unless changed."""
    while True:
        print("\nPress Enter to keep a value.")
        new = replace(dims)
        new.blades = ask_int("Number of main blades", dims.blades, lo=3, hi=40)
        new.d2 = ask_float("D2 outlet diameter", dims.d2, "mm", lo=5)
        new.b2 = ask_float("b2 outlet width", dims.b2, "mm", lo=0.3)
        new.d1t = ask_float("D1t inlet tip diameter", dims.d1t, "mm", lo=2)
        new.d1h = ask_float("D1h inlet hub diameter", dims.d1h, "mm", lo=1)
        new.lz = ask_float("Lz axial length", dims.lz, "mm", lo=1)
        new.beta2 = ask_float("Outlet backsweep, from radial", dims.beta2, "deg", lo=0, hi=65)
        new.blade_t = ask_float("Blade thickness", dims.blade_t, "mm", lo=0.2)
        new.hub_t = ask_float("Hub skin thickness", dims.hub_t, "mm", lo=0.3)
        new.bore_d = ask_float("Shaft bore diameter", dims.bore_d, "mm", lo=0)
        problem = geometry_problem(new, ch)
        if problem:
            print(f"    {problem} Please try again.")
            continue
        _, mdot, _ = inlet_totals(duty)
        flow = inlet_flow(duty, mdot, duty.speed * math.pi / 30, new.d1t / 1000,
                          new.d1h / 1000, new.blades, new.blade_t / 1000)
        if flow is None:
            print("    The eye chokes with these inlet diameters. Please try again.")
            continue
        if (new.d1t, new.d1h, new.blades, new.blade_t) != (dims.d1t, dims.d1h, dims.blades,
                                                         dims.blade_t):
            new.beta1h, new.beta1t = round(flow["beta1h"], 1), round(flow["beta1t"], 1)
            print(f"    Inlet blade angles updated to the new flow: {new.beta1h} / {new.beta1t} deg")
        new.beta1h = ask_float("Blade inlet angle at hub, from axial", new.beta1h, "deg", lo=0, hi=80)
        new.beta1t = ask_float("Blade inlet angle at tip, from axial", new.beta1t, "deg", lo=0, hi=80)
        return new


def geometry_problem(dims, ch):
    """Return a message if the dimensions cannot make a valid model, else ''."""
    if not dims.d1h < dims.d1t < dims.d2:
        return "Need D1 hub < D1 tip < D2."
    if not dims.b2 < dims.lz:
        return "Need b2 < axial length."
    if dims.bore_d + 2 * dims.wall > dims.d1h:
        return (f"The shaft bore ({dims.bore_d} mm) plus a {dims.wall} mm wall does not fit "
                f"inside the inlet hub diameter ({dims.d1h} mm).")
    if dims.blade_t >= 0.5 * math.pi * dims.d1h / dims.blades:
        return "Blades are too thick for the hub circumference."
    if ch.hub_style == "solid" and dims.back_t < dims.hub_t + 0.5:
        return "Back plate must be at least 0.5 mm thicker than the hub skin."
    return ""


# =========================================================================== #
# Geometry (pure Python, mm): meridional contours and blade camber lines
# =========================================================================== #
def _arc_stations(curve, n, fine=2000):
    """Parameters of n points at equal arc length along curve(t), t in [0, 1]."""
    ts = [i / fine for i in range(fine + 1)]
    pts = [curve(t) for t in ts]
    s = [0.0]
    for a, b in zip(pts, pts[1:]):
        s.append(s[-1] + math.dist(a, b))
    out, j = [], 0
    for k in range(n):
        target = s[-1] * k / (n - 1)
        while j < fine - 1 and s[j + 1] < target:
            j += 1
        span = s[j + 1] - s[j]
        frac = (target - s[j]) / span if span > 0 else 0.0
        out.append(ts[j] + frac * (ts[j + 1] - ts[j]))
    return out, s[-1]


def _inward_offset(curve, t, dist, dt=1e-6):
    """Point of curve(t) moved `dist` into the hub (normal to the contour, meridional plane)."""
    t0, t1 = max(0.0, t - dt), min(1.0, t + dt)
    (ra, za), (rb, zb) = curve(t0), curve(t1)
    tr, tz = rb - ra, zb - za
    norm = math.hypot(tr, tz)
    r, z = curve(t)
    return r + dist * tz / norm, z - dist * tr / norm


class ImpellerGeometry:
    """Points for CATIA. Meridional plane: r = distance from Z axis, z = axial.
    Outlet hub at z = 0, inlet plane at z = lz; flow enters downwards along -Z."""

    def __init__(self, dims, ch):
        self.dims, self.ch = dims, ch
        d = dims
        self.r2, self.r1t, self.r1h = d.d2 / 2, d.d1t / 2, d.d1h / 2
        self.nose_h = self.r1h                      # rounded nose above the eye
        self.hub_offset = d.hub_t / 2               # revolve surface = middle of the hub skin
        self.r_bore = d.bore_d / 2

        self.hub_profile = self._hub_profile()
        self.shroud_profile = [self.shroud(t) for t in _arc_stations(self.shroud, 12)[0]]
        self.theta_hub, self.theta_shroud, self.wrap = self._wrap_functions()
        self.main_hub, self.main_shroud = self._blade(0.0, 1.0, N_BLADE_POINTS, 0.0)
        if ch.splitters:
            start = 1.0 - ch.splitter_len
            half_pitch = math.pi / d.blades
            self.split_hub, self.split_shroud = self._blade(start, 1.0, N_SPLITTER_POINTS, half_pitch)
        else:
            self.split_hub = self.split_shroud = None

    # meridional contours, parameter t in [0, 1] from inlet to outlet
    def hub(self, t):
        a = math.pi / 2 * t
        return (self.r2 - (self.r2 - self.r1h) * math.cos(a), self.dims.lz * (1 - math.sin(a)))

    def shroud(self, t):
        a = math.pi / 2 * t
        return (self.r2 - (self.r2 - self.r1t) * math.cos(a),
                self.dims.lz - (self.dims.lz - self.dims.b2) * math.sin(a))

    def nose(self, t):                             # t = 0 on the axis, 1 at the eye hub
        a = math.pi / 2 * t
        return (self.r1h * math.sin(a), self.dims.lz + self.nose_h * math.cos(a))

    def _hub_profile(self):
        """Revolve profile: nose (from inside the bore) + hub contour, moved to mid-skin."""
        t_start = 2 / math.pi * math.asin(min(1.0, 0.5 * self.r_bore / self.r1h))
        nose = lambda t: self.nose(t_start + (1 - t_start) * t)
        pts = [_inward_offset(nose, t, self.hub_offset) for t in _arc_stations(nose, 8)[0]]
        pts += [_inward_offset(self.hub, t, self.hub_offset) for t in _arc_stations(self.hub, 18)[0][1:]]
        return pts

    def _wrap_functions(self):
        """Wrap angle theta(x), x = 0..1 along the meridional length, for hub and shroud.
        Blade angle beta from meridional: tan(beta) = -r dtheta/dm (theta falls along the flow,
        impeller turns towards +theta). End slopes match the blade angles exactly; both
        curves end at the same wrap so leading and trailing edges are radial."""
        d = self.dims
        hub = self._length_table(self.hub)
        shroud = self._length_table(self.shroud)
        b1h, b1t, b2 = (math.radians(a) for a in (d.beta1h, d.beta1t, d.beta2))

        def linear_beta_wrap(table, beta_in, beta_out):
            total, (m_prev, r_prev) = 0.0, table[0]
            f_prev = math.tan(beta_in) / r_prev
            length = table[-1][0]
            for m, r in table[1:]:
                beta = beta_in + (beta_out - beta_in) * m / length
                f = math.tan(beta) / r
                total -= 0.5 * (f + f_prev) * (m - m_prev)
                m_prev, f_prev = m, f
            return total

        wrap = linear_beta_wrap(shroud, b1t, b2)

        def hermite(table, beta_in, beta_out):
            length = table[-1][0]
            r_in, r_out = table[0][1], table[-1][1]
            s0 = -length * math.tan(beta_in) / r_in
            s1 = -length * math.tan(beta_out) / r_out
            return lambda x: ((x ** 3 - 2 * x ** 2 + x) * s0 + (-2 * x ** 3 + 3 * x ** 2) * wrap
                              + (x ** 3 - x ** 2) * s1)

        return hermite(hub, b1h, b2), hermite(shroud, b1t, b2), wrap

    @staticmethod
    def _length_table(curve, fine=2000):
        """[(m, r)] with m = meridional length from the inlet."""
        table, m, prev = [], 0.0, curve(0.0)
        table.append((0.0, prev[0]))
        for i in range(1, fine + 1):
            p = curve(i / fine)
            m += math.dist(prev, p)
            table.append((m, p[0]))
            prev = p
        return table

    def _curve_param_at_fraction(self, curve, fractions):
        """Map meridional-length fractions to curve parameters."""
        ts, _ = _arc_stations(curve, 2001)
        return [ts[round(f * 2000)] for f in fractions]

    def _blade(self, x0, x1, n, rotation):
        """Hub-root and tip points (x, y, z) of one blade between length fractions x0..x1."""
        # cosine spacing: points crowd at both edges so the CATIA spline keeps the edge angles
        xs = [x0 + (x1 - x0) * (1 - math.cos(math.pi * k / (n - 1))) / 2 for k in range(n)]
        base = math.pi / 2 + rotation                # first blade's leading edge on +Y
        hub_pts, tip_pts = [], []
        for x, t in zip(xs, self._curve_param_at_fraction(self.hub, xs)):
            r, z = _inward_offset(self.hub, t, self.hub_offset)   # blade root inside the hub skin
            th = base + self.theta_hub(x)
            hub_pts.append((r * math.cos(th), r * math.sin(th), z))
        for x, t in zip(xs, self._curve_param_at_fraction(self.shroud, xs)):
            r, z = self.shroud(t)
            th = base + self.theta_shroud(x)
            tip_pts.append((r * math.cos(th), r * math.sin(th), z))
        return hub_pts, tip_pts

    def hub_z_at(self, r):
        """Design hub height at radius r (channel part)."""
        if r <= self.r1h:
            return self.dims.lz
        c = (self.r2 - r) / (self.r2 - self.r1h)
        return self.dims.lz * (1 - math.sin(math.acos(max(-1.0, min(1.0, c)))))

    def blade_angles(self, pts):
        """Blade angle from meridional at both ends of a point list (for checking)."""
        def angle(p, q):
            rp, rq = math.hypot(p[0], p[1]), math.hypot(q[0], q[1])
            dm = math.hypot(rq - rp, q[2] - p[2])
            dth = math.atan2(q[1], q[0]) - math.atan2(p[1], p[0])
            dth = (dth + math.pi) % (2 * math.pi) - math.pi
            return math.degrees(math.atan2(-0.5 * (rp + rq) * dth, dm))
        return angle(pts[0], pts[1]), angle(pts[-2], pts[-1])


# =========================================================================== #
# CATIA
# =========================================================================== #
def build_in_catia(duty, ch, dims, geo, name):
    from pycatia import catia
    from pycatia.enumeration.enumeration_types import cat_limit_mode, cat_prism_orientation
    from pycatia.scripts.vba import vba_nothing

    application = catia()
    application.documents.add("Part")
    document = application.active_document
    part = document.part
    body = part.main_body
    hsf = part.hybrid_shape_factory
    shpfac = part.shape_factory
    selection = document.selection
    plane_xy = part.origin_elements.plane_xy

    try:
        document.product.part_number = name
    except Exception:
        pass

    construction = part.hybrid_bodies.add()
    construction.name = "construction_elements"

    def ref(obj):
        return part.create_reference_from_object(obj)

    def add(shape, label):
        shape.name = label
        construction.append_hybrid_shape(shape)
        return shape

    def update(label):
        try:
            part.update()
        except Exception as exc:
            raise RuntimeError(f"CATIA could not update '{label}'. Look for the feature in red "
                               f"in the specification tree to see why.") from exc
        print(f"  ok  {label}")

    def update_or_reverse(label, reverse):
        try:
            update(label)
        except RuntimeError:
            reverse()
            update(f"{label} (direction reversed)")

    def hide(*objects):
        selection.clear()
        for obj in objects:
            selection.add(obj)
        selection.vis_properties.set_show(1)
        selection.clear()

    def point(x, y, z):
        return hsf.add_new_point_coord(x, y, z)

    def spline(points, label):
        s = hsf.add_new_spline()
        for x, y, z in points:
            s.add_point(point(x, y, z))
        return add(s, label)

    def revolve(profile_rz, label):
        profile = spline([(0.0, r, z) for r, z in profile_rz], f"{label}_profile")
        update(f"{label} profile")
        surface = add(hsf.add_new_revol(ref(profile), 0, 360, ref(z_axis)), label)
        update(label)
        return surface

    def blade_surface(hub_pts, tip_pts, label):
        root = spline(hub_pts, f"{label}_hub_curve")
        tip = spline(tip_pts, f"{label}_tip_curve")
        update(f"{label} curves")
        le_root = add(hsf.add_new_point_on_curve_from_percent(ref(root), 0.0, False), f"{label}_le_hub")
        le_tip = add(hsf.add_new_point_on_curve_from_percent(ref(tip), 0.0, False), f"{label}_le_tip")
        le = add(hsf.add_new_line_pt_pt(ref(le_root), ref(le_tip)), f"{label}_leading_edge")
        update(f"{label} leading edge")
        loft = hsf.add_new_loft()
        loft.add_section_to_loft(ref(root), 1, vba_nothing)
        loft.add_section_to_loft(ref(tip), 1, vba_nothing)
        loft.add_guide(ref(le))
        add(loft, label)
        update(f"{label} surface")
        return loft

    def thicken(surface, thickness, label):
        solid = shpfac.add_new_thick_surface(ref(surface), 0, thickness / 2, thickness / 2)
        solid.name = label
        update(label)
        return solid

    def circular_pattern(feature, count, label):
        pattern = shpfac.add_new_circ_pattern(feature, 1, count, 1.0, 360.0 / count, 1, 1,
                                              ref(origin), ref(z_axis), True, 0.0, True)
        pattern.set_rotation_axis(ref(z_axis))
        pattern.name = label
        update(label)
        return pattern

    def sketch_on(plane, label):
        sketch = body.sketches.add(ref(plane))
        sketch.name = label
        return sketch, sketch.open_edition()

    def ring_sketch(plane, r_in, r_out, label):
        sketch, f2d = sketch_on(plane, label)
        f2d.create_closed_circle(0, 0, r_out)
        if r_in > 0:
            f2d.create_closed_circle(0, 0, r_in)
        sketch.close_edition()
        update(label)
        return sketch

    print(f"\nBuilding {name} in CATIA ...")
    hide(plane_xy, part.origin_elements.plane_yz, part.origin_elements.plane_zx)
    part.in_work_object = body

    # Axis
    z_dir = hsf.add_new_direction_by_coord(0, 0, 1)
    origin = add(point(0, 0, 0), "origin_point")
    top = dims.lz + geo.nose_h + dims.back_t + 10
    z_axis = add(hsf.add_new_line_pt_dir(ref(origin), z_dir, -top, top, False), "z_axis")
    update("Z axis")

    # Flow path surfaces
    hub_surface = revolve(geo.hub_profile, "hub_surface")
    revolve(geo.shroud_profile, "shroud_surface")          # reference only (casing contour)

    # Blade surfaces
    main_blade = blade_surface(geo.main_hub, geo.main_shroud, "main_blade")
    splitter = None
    if geo.split_hub:
        splitter = blade_surface(geo.split_hub, geo.split_shroud, "splitter_blade")

    # Hub solid
    part.in_work_object = body
    thicken(hub_surface, dims.hub_t, "hub_skin")
    r_bore = dims.bore_d / 2
    if ch.hub_style == "solid":
        def plane_at(z, label):
            pt = add(point(0, 0, z), f"{label}_point")
            plane = add(hsf.add_new_plane_offset_pt(ref(plane_xy), ref(pt)), label)
            update(label)
            return plane

        back_face = plane_at(-dims.back_t, "back_face_plane")
        back_mid = plane_at(-dims.back_t / 2, "back_mid_plane")
        # fill everything between the back face and the underside of the hub skin
        fill_sketch = ring_sketch(back_face, r_bore, geo.r2 - dims.hub_t, "hub_fill_sketch")
        fill = shpfac.add_new_pad(fill_sketch, 1.0)
        fill.direction_orientation = cat_prism_orientation.index("catRegularOrientation")
        fill.first_limit.limit_mode = cat_limit_mode.index("catUpToNextLimit")
        fill.name = "hub_fill"

        def reverse_fill():
            fill.direction_orientation = cat_prism_orientation.index("catInverseOrientation")

        update_or_reverse("hub fill (pad up to next)", reverse_fill)
        back_sketch = ring_sketch(back_mid, r_bore, geo.r2, "back_plate_sketch")
        back = shpfac.add_new_pad(back_sketch, dims.back_t / 2)
        back.is_symmetric = True                             # z = -back_t .. 0 either way
        back.name = "back_plate"
        update("back plate")
    else:
        r_sleeve = r_bore + dims.wall
        sleeve_sketch = ring_sketch(plane_xy, r_bore, r_sleeve, "sleeve_sketch")
        sleeve = shpfac.add_new_pad(sleeve_sketch, 1.0)
        sleeve.direction_orientation = cat_prism_orientation.index("catRegularOrientation")
        sleeve.first_limit.limit_mode = cat_limit_mode.index("catUpToNextLimit")
        sleeve.name = "sleeve"

        def reverse_sleeve():
            sleeve.direction_orientation = cat_prism_orientation.index("catInverseOrientation")

        update_or_reverse("sleeve (pad up to next)", reverse_sleeve)
        r_rib = rib_end_radius(geo, r_sleeve)
        rib_sketch, f2d = sketch_on(plane_xy, "rib_sketch")
        f2d.create_line(r_sleeve, 0, r_rib, 0)
        rib_sketch.close_edition()
        update("rib sketch")
        rib = shpfac.add_new_stiffener(rib_sketch)
        rib.is_from_top = True
        rib.thickness.value = round(max(1.5, 0.04 * dims.d2), 1)
        rib.name = "rib"
        update_or_reverse("rib (stiffener)", rib.reverse_depth)
        circular_pattern(rib, N_RIBS, "rib_pattern")

    # Blades
    main_solid = thicken(main_blade, dims.blade_t, "main_blade_solid")
    circular_pattern(main_solid, dims.blades, "main_blade_pattern")
    if splitter is not None:
        split_solid = thicken(splitter, dims.blade_t, "splitter_blade_solid")
        circular_pattern(split_solid, dims.blades, "splitter_blade_pattern")

    # Shaft bore through everything (mirrored, so its direction does not matter)
    bore_sketch = ring_sketch(plane_xy, 0, r_bore, "bore_sketch")
    bore = shpfac.add_new_pocket(bore_sketch, top)
    bore.is_symmetric = True
    bore.name = "bore"
    update("bore")

    hide(construction)
    try:
        application.active_window.active_viewer.reframe()
    except Exception:
        pass
    print("Model finished.")
    return application, document


def rib_end_radius(geo, r_start):
    """Ribs under a shell hub stop where the hub is still at least 30 % of Lz high."""
    target = 0.3 * geo.dims.lz
    r_end = r_start
    r = r_start
    while r < geo.r2:
        if geo.hub_z_at(r) - geo.dims.hub_t < target:
            break
        r_end = r
        r += 0.1
    return round(max(r_end, r_start + 1.0), 1)


def save_files(application, document, folder, name, report_lines):
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, name)
    candidate, k = base, 1
    while os.path.exists(candidate + ".CATPart") or os.path.exists(candidate + ".txt"):
        k += 1
        candidate = f"{base}_{k}"
    with open(candidate + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")
    print(f"  report saved:  {candidate}.txt")
    if document is not None:
        document.com_object.SaveAs(os.path.abspath(candidate + ".CATPart"))
        print(f"  part saved:    {candidate}.CATPart")


# =========================================================================== #
# Main
# =========================================================================== #
def design_once():
    duty = ask_duty()
    ch = ask_choices(duty.machine)
    try:
        dims, notes = size_impeller(duty, ch)
        problem = geometry_problem(dims, ch)
        if problem:
            raise DesignError(problem + " Change the bore or blade inputs.")
        res = evaluate(duty, ch, dims)
    except DesignError as exc:
        print(f"\n  Cannot size this impeller: {exc}")
        return
    lines = report(duty, ch, dims, res, notes)
    print("\n" + "\n".join(lines))

    while ask_yes("Change any dimension before building?", False):
        dims = ask_overrides(duty, ch, dims)
        try:
            res = evaluate(duty, ch, dims)
        except DesignError as exc:
            print(f"\n  {exc}")
            continue
        lines = report(duty, ch, dims, res, [])
        print("\n" + "\n".join(lines))

    geo = ImpellerGeometry(dims, ch)
    tag = "C" if duty.machine == "compressor" else "F"
    split = f"+{dims.blades}" if ch.splitters else ""
    name = f"impeller_{tag}_Z{dims.blades}{split}_D{dims.d2:.0f}"

    application = document = None
    if ask_yes("Build it in CATIA now?", True):
        try:
            application, document = build_in_catia(duty, ch, dims, geo, name)
        except ImportError:
            print("  pycatia is not installed: run  pip install -U pycatia")
        except RuntimeError as exc:
            print(f"\n  {exc}")
    folder = _input("  Save the report (and part) to folder (Enter = don't save): ")
    if folder:
        try:
            save_files(application, document, folder, name, lines)
        except Exception as exc:
            print(f"  Could not save: {exc}")


def main():
    print("=" * 72)
    print(" Centrifugal impeller generator - press Enter to keep [defaults]")
    print("=" * 72)
    while True:
        design_once()
        if not ask_yes("\nDesign another impeller?", False):
            break


if __name__ == "__main__":
    main()
