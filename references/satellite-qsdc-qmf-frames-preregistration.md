# Pre-registration: quantum-memory-free QSDC's frames and key pool, on synthetic series only

QSDC extension C of three. Written and committed on 2026-12-10, on the owner's choice of that day: A, B and C in
order, each pre-registered and frozen, computation only, in Python and TypeScript, shown in a table that shares no
axis with the page's figures, and not counted as revenue. It is frozen at its SHA-256 in
`scripts/qsdc_qmf_frames_check.py` before this project's code computes any value below.

## What is known, said first

- The source is Zhang et al., Light Sci. Appl. 11, 83 (2022; CC BY 4.0), its Materials and methods. The same paper is
  the source of extension B.
- Each frame $`i`$ must fix its information length $`k_i`$ and its code length $`n_i`$ before it is sent:
  - (11) $`k_i/n_i \le l/n_i - I_{i-1}(A{:}E)`$;
  - (12) $`l/n_i \le I_{i-1}(A{:}B)`$.
  - Both use the previous frame's values, since $`I_i(A{:}E)`$ is known only after frame $`i`$ is sent. The paper
    says this is why earlier QSDC needed quantum memory.
- The two states:
  - Preparing: the pool holds less key than $`k_i`$. No message is sent, a random string is sent instead, and a
    decoded frame adds a key of length $`n_i\left[R_i - I_i(A{:}E)\right]`$, with $`R_i = l/n_i`$.
  - Communication: $`k_i`$ pool bits encrypt the message by one-time pad. A decoded frame delivers it and also
    distils a key. A frame that fails is resent with new pool key.
- The paper gives no length for the key distilled in the communication state, and no rule for the first frame.
- No frame-by-frame measurement is published, so only synthetic series are used here.
- Nothing about these series has been computed before this was written.

## The question

Under Zhang et al.'s rules, does this project's bookkeeping keep the rules it states? That is: (11) and (12) for
every frame, no message bit while the pool is short, the pool conserved, and a stop only by the closed form. On a
channel that gets worse or better from frame to frame, how often does the previous frame's estimate fail the
frame's own values? That lag is the scheme's known weakness on a channel that changes; it is reported, deciding
nothing.

## Fixed here

- $`l = 10{,}000`$ bits per frame; 40 frames per series.
- Per pulse, at loss $`L`$ dB, using B's inferred gain and gap ($`Q^{Bob} = \mu\,\eta^{Alice}\eta^{Bob}T^2`$,
  $`g = 1/(T\eta^{Bob})`$, Table 1's device):
  - $`I(A{:}B) = Q^{Bob}\left[1 - h(e_x)\right]`$ (Eq. 3 at equality, an ideal code);
  - $`I(A{:}E) = g\,Q^{Bob} h(e_z)`$ (Eq. 9 with $`Q^{Eve} = g\,Q^{Bob}`$).
- Error rates: linear in loss between Table 1's rows, $`(6.0, 0.001, 0.0003)`$ and $`(15.8, 0.025, 0.0004)`$ as
  (dB, $`e_x`$, $`e_z`$), held at the nearer row outside them. This is an assumption: the paper only says the error
  rates lie between the two rows.
- Three series, $`i = 0, \ldots, 39`$:
  - flat: $`L_i = 6`$;
  - worse: $`L_i = 6 + 12\,i/39`$;
  - better: $`L_i = 18 - 12\,i/39`$.
- Frame 0's previous values are frame 0's own, an assumed pilot.
- Each frame:
  - It stops the series if $`I_{i-1}(A{:}B) \le I_{i-1}(A{:}E)`$. The stop is the only one, and it is a closed
    form.
  - Otherwise $`n_i = \lceil l / I_{i-1}(A{:}B) \rceil`$ and $`k_i = \max\left(0, \lfloor l - n_i I_{i-1}(A{:}E) \rfloor\right)`$.
  - The state is communication if the pool holds at least $`k_i > 0`$ bits, and preparing otherwise.
  - The frame decodes if $`l/n_i \le I_i(A{:}B)`$, an ideal code at the frame's own value.
  - In communication, $`k_i`$ pool bits are used whether or not the frame decodes. A decoded frame delivers
    $`k_i`$ message bits.
  - A decoded frame in either state adds $`\lfloor l - n_i I_i(A{:}E) \rfloor`$ key bits, if positive. The
    communication state uses the preparing state's length; this is inferred.
  - The frame's leakage is $`n_i I_i(A{:}E)`$ and its budget is $`l - k_i`$. "(11) fails at the frame's own value"
    means that, in a communication frame, the leakage exceeds the budget. "(12) fails at the frame's own value"
    means that the frame does not decode.

## The checks

1. Every frame that is sent satisfies (11) and (12) with the previous frame's values.
2. No message bit is sent in a preparing frame, and no frame uses more pool bits than the pool holds.
3. The pool is conserved: at every frame, the pool after equals the pool before plus the bits added minus the bits
   used, and the series' totals agree.
4. Frame 0 of every series is a preparing frame (the pool starts empty).
5. A series stops at frame $`i`$ only where $`I_{i-1}(A{:}B) \le I_{i-1}(A{:}E)`$, and sends nothing from there on.
6. Reported, deciding nothing: for each series, the frames that decode and that do not, the communication frames in
   which (11) fails at the frame's own value, the message bits delivered, the key bits added and used, the pool at
   the end, and the frame at which it stopped, if any.
7. The two implementations agree: every frame's integers are equal exactly in Python and TypeScript, and every real
   value to a relative $`10^{-9}`$.

A check that does not pass is reported as not passing; nothing above is tuned after the run.

## What is not claimed

- Any measured frame: the series are synthetic.
- That the gain formula, the communication state's key length or frame 0's pilot are Zhang et al.'s. Each is
  inferred or assumed and labelled so.
- That QMF removes the need for quantum memory under every attack: the bound is for collective attacks on single
  photons, asymptotically.
- Anything about a satellite.

## On the page

At most one row in a table without axes ("QSDC models not on this figure") on the satellite page. It is labelled:
bookkeeping of Zhang et al.'s frame rules on synthetic loss series; the lag of a frame-to-frame estimate; not
measured; not tried on a satellite. Its figures come from this check's record. The page's QSDC figure gains no line
and no point.
