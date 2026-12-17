(* ::Package:: *)
(* saddles.wls -- the D-term L_D of paper eq:W2-LD and the structure T^ab nabla_a F_cd nabla_b F^cd of eq:W2-F4,
   evaluated on the supersymmetric Euclidean saddles of minimal gauged supergravity:
     RN   Euclidean Romans (dyonic Reissner-Nordstrom) on S^1 x Sigma_g, kappa = 1, 0, -1   [BCHR 2106.04581 Sec 3.2.2]
     TN   AdS-Taub-NUT, SU(2) x U(1) squashed sphere                                       [BCHR Sec 3.2.4]
     UU   U(1) x U(1) squashed sphere (Euclidean AdS4 with an instanton)                      [BCHR Sec 3.2.3, MPS 1110.6400]
     KN   supersymmetric complex Euclidean Kerr-Newman                                       [BCHR Sec 3.2.5]
   Paper: sec:holo-mu (the paragraph on S_D after eq:W2-BCsaddles) and app:W2-Dterm (eq:W2-LD, eq:W2-F4).
   Conventions: L = 1; Euclidean; field equations of R + 6 - F^2/4 (BCHR, the normalization of eq:W2-F4):
     R_ab = -3 g_ab + T_ab/2,  T_ab = F_ac F_b^c - g_ab F^2/4,  nabla^a F_ab = 0.
   Riemann R^a_bcd = d_c Gamma^a_bd - ..., R_bd = R^a_bad (sphere positive).  eps_abcd = sqrt(g) [abcd],
   dual X~_ab = eps_abcd X^cd/2, X+- = (X +- X~)/2, W~ on the first pair.  A = F+.F+, Abar = F-.F- (full contractions).
   The Lorentzian density of eq:W2-LD continues to the same expression with Lorentzian (+,-) parts replaced by the
   Euclidean (-,+) parts; it is symmetric under the exchange, so the Euclidean L_D below is eq:W2-LD with c.c. read as
   the exchange of the two chiralities.  Integrals: I_X = integral of sqrt(g) X d^4x over the whole saddle.
   Killing spinors: [nabla_m + Gamma_m/2 - i A^M_m + (i/4) F^M_np Gamma^np Gamma_m] eps = 0 (MPS 1110.6400 (2.3)),
   F^M = F/2; tested through the first-order integrability matrices at a point (kernel dimension).
   Optional (needs Mathematica; tested with 13.0.1). Run from the verification directory:
     nice -n 19 wolframscript -file scripts/fourd/saddles.wls     (456 s, 0.3 GB recorded; exit status 1 on failure) *)

$MessagePrePrint = (Short[#, 3] &);
tStart = AbsoluteTime[];
wp = 60; tol = 10^-40;
pass = 0; fail = 0; expected = 46;
claim[name_String, ok_, info_ : ""] := Module[{o = TrueQ[ok]},
   If[o, pass++, fail++]; Print[If[o, "PASS ", "FAIL "], name, "  ", info]];
claim[name_, ___] := (fail++; Print["FAIL ", name, "   (claim called wrongly)"]);
zeroQ[e_] := TrueQ[Union[Flatten[{Simplify[Together[e]]}]] === {0}];

(* ------------------------------------------------------------------ toolkit *)
tkTog[e_] := Together[e];
tkGeo[xX_List, gM_List, aV_List, gs_] := Module[{gi, dg, chr, dchr, riemU, riem, ric, rs, wey, fF, dF, eps, nn = 4},
  gi = Map[tkTog, Inverse[gM], {2}];
  dg = Table[D[gM[[ia, ib]], xX[[ic]]], {ia, nn}, {ib, nn}, {ic, nn}];
  chr = Map[tkTog, Table[Sum[gi[[ia, id]] (dg[[id, ic, ib]] + dg[[id, ib, ic]] - dg[[ib, ic, id]]), {id, nn}]/2,
     {ia, nn}, {ib, nn}, {ic, nn}], {3}];
  dchr = Table[D[chr[[ia, ib, ic]], xX[[id]]], {ia, nn}, {ib, nn}, {ic, nn}, {id, nn}];
  riemU = Table[dchr[[ia, ib, id, ic]] - dchr[[ia, ib, ic, id]] +
      Sum[chr[[ia, ic, ie]] chr[[ie, ib, id]] - chr[[ia, id, ie]] chr[[ie, ib, ic]], {ie, nn}],
    {ia, nn}, {ib, nn}, {ic, nn}, {id, nn}];
  riem = Map[tkTog, Table[Sum[gM[[ia, ie]] riemU[[ie, ib, ic, id]], {ie, nn}], {ia, nn}, {ib, nn}, {ic, nn}, {id, nn}], {4}];
  ric = Map[tkTog, Table[Sum[riemU[[ia, ib, ia, id]], {ia, nn}], {ib, nn}, {id, nn}], {2}];
  rs = tkTog[Total[gi ric, 2]];
  wey = Map[tkTog, Table[riem[[ia, ib, ic, id]] -
       (gM[[ia, ic]] ric[[ib, id]] - gM[[ia, id]] ric[[ib, ic]] - gM[[ib, ic]] ric[[ia, id]] + gM[[ib, id]] ric[[ia, ic]])/2 +
       rs (gM[[ia, ic]] gM[[ib, id]] - gM[[ia, id]] gM[[ib, ic]])/6, {ia, nn}, {ib, nn}, {ic, nn}, {id, nn}], {4}];
  fF = Map[tkTog, Table[D[aV[[ib]], xX[[ia]]] - D[aV[[ia]], xX[[ib]]], {ia, nn}, {ib, nn}], {2}];
  dF = Map[tkTog, Table[D[fF[[ia, ib]], xX[[ic]]] - Sum[chr[[ie, ic, ia]] fF[[ie, ib]] + chr[[ie, ic, ib]] fF[[ia, ie]], {ie, nn}],
     {ic, nn}, {ia, nn}, {ib, nn}], {3}];
  eps = gs LeviCivitaTensor[4, List];
  <|"X" -> xX, "g" -> gM, "gi" -> gi, "sg" -> gs, "chr" -> chr, "riem" -> riem, "ric" -> ric, "R" -> rs,
    "W" -> wey, "F" -> fF, "dF" -> dF, "eps" -> eps|>];
tkUp2[gd_, x_] := gd["gi"] . x . gd["gi"];
tkDot2[gd_, x_, y_] := Total[x tkUp2[gd, y], 2];
tkDual2[gd_, x_] := Module[{xu = tkUp2[gd, x]}, Table[Total[gd["eps"][[ia, ib]] xu, 2]/2, {ia, 4}, {ib, 4}]];
tkUp4[gd_, w_] := Module[{gi = gd["gi"]}, Table[Sum[gi[[ia, ie]] gi[[ib, if]] gi[[ic, ig]] gi[[id, ih]] w[[ie, if, ig, ih]],
     {ie, 4}, {if, 4}, {ig, 4}, {ih, 4}], {ia, 4}, {ib, 4}, {ic, 4}, {id, 4}]];
tkDot4[gd_, w1_, w2_] := Total[Flatten[w1 tkUp4[gd, w2]]];
tkDual4[gd_, w_] := Module[{epsU = Table[Sum[gd["gi"][[ic, ie]] gd["gi"][[id, if]] gd["eps"][[ia, ib, ie, if]], {ie, 4}, {if, 4}],
      {ia, 4}, {ib, 4}, {ic, 4}, {id, 4}]},
   Table[Sum[epsU[[ia, ib, ie, if]] w[[ie, if, ic, id]], {ie, 4}, {if, 4}]/2, {ia, 4}, {ib, 4}, {ic, 4}, {id, 4}]];
tkWF[gd_, w_, x_] := Module[{xu = tkUp2[gd, x]}, Table[Total[w[[ia, ib]] xu, 2], {ia, 4}, {ib, 4}]];
tkCovD2[gd_, y_] := Module[{crd = gd["X"], chr = gd["chr"]},
   Table[D[y[[ia, ib]], crd[[ic]]] - Sum[chr[[ie, ic, ia]] y[[ie, ib]] + chr[[ie, ic, ib]] y[[ia, ie]], {ie, 4}],
    {ic, 4}, {ia, 4}, {ib, 4}]];                                   (* [[c,a,b]] = nabla_c Y_ab *)
tkDiv2[gd_, y_] := Module[{dy = tkCovD2[gd, y], gi = gd["gi"]}, Table[Sum[gi[[ic, ia]] dy[[ic, ia, ib]], {ic, 4}, {ia, 4}], {ib, 4}]];
tkGrad[gd_, s_] := D[s, {gd["X"]}];
tkLap[gd_, s_] := Module[{crd = gd["X"], sg = gd["sg"]}, Sum[D[sg (gd["gi"] . D[s, {crd}])[[ia]], crd[[ia]]], {ia, 4}]/sg];
tkVdot[gd_, u_, v_] := u . gd["gi"] . v;
tkStress[gd_] := Module[{fF = gd["F"], gi = gd["gi"]}, fF . gi . Transpose[fF] - gd["g"] tkDot2[gd, fF, fF]/4];
tkEOM[gd_] := Module[{ein, max},
   ein = gd["ric"] + 3 gd["g"] - tkStress[gd]/2;
   max = Table[Sum[D[gd["sg"] tkUp2[gd, gd["F"]][[ia, ib]], gd["X"][[ia]]], {ia, 4}], {ib, 4}]/gd["sg"];
   Join[Flatten[ein], max]];
tkParts[gd_] := Module[{fF = gd["F"], fd, w = gd["W"], wd},
   fd = tkDual2[gd, fF]; wd = tkDual4[gd, w];
   Map[tkTog, <|"Fp" -> (fF + fd)/2, "Fm" -> (fF - fd)/2, "Wp" -> (w + wd)/2, "Wm" -> (w - wd)/2|>, {-1}]];

(* the eleven terms of eq:W2-LD, in its order; cD multiplies the coefficient 816 (control) *)
tkLDterms[gd_, pp_, cD_ : 1] := Module[{fp = pp["Fp"], fm = pp["Fm"], wp = pp["Wp"], wm = pp["Wm"], aP, aM, wfP, wfM, vP, vM,
    gaP, gaM, st, stU, fwfP, fwfM, dfP, dfM, gi = gd["gi"]},
   aP = tkTog[tkDot2[gd, fp, fp]]; aM = tkTog[tkDot2[gd, fm, fm]];
   wfP = Map[tkTog, tkWF[gd, wp, fp], {2}]; wfM = Map[tkTog, tkWF[gd, wm, fm], {2}];
   vP = Map[tkTog, tkDiv2[gd, wfP]]; vM = Map[tkTog, tkDiv2[gd, wfM]];     (* nabla^a (W F)_ab *)
   gaP = Map[tkTog, tkGrad[gd, aP]]; gaM = Map[tkTog, tkGrad[gd, aM]];
   st = Map[tkTog, tkStress[gd], {2}]; stU = Map[tkTog, gi . st . gi, {2}];
   fwfP = tkTog[tkDot2[gd, fp, wfP]]; fwfM = tkTog[tkDot2[gd, fm, wfM]];
   dfP = Map[tkTog, tkCovD2[gd, fp], {3}]; dfM = Map[tkTog, tkCovD2[gd, fm], {3}];
   tkTog /@ {
     96 (tkDot4[gd, wp, wp] - 6 aP) (tkDot4[gd, wm, wm] - 6 aM),
     768 tkVdot[gd, vP, vM],
     24 tkLap[gd, aP] tkLap[gd, aM],
     1536 aP aM,
     -816 cD tkVdot[gd, gaP, gaM],
     24 gaP . stU . gaM,
     384 (aM fwfP + aP fwfM),
     192 fwfM fwfP,
     -192 Total[(gi . wfM . gi) (st . gi . wfP), 2],
     -96 (Sum[(gi . gaM)[[ic]] tkDot2[gd, dfP[[ic]], wfP], {ic, 4}] + Sum[(gi . gaP)[[ic]] tkDot2[gd, dfM[[ic]], wfM], {ic, 4}]),
     -384 (gaM . tkUp2[gd, fp] . vP + gaP . tkUp2[gd, fm] . vM)}];
tkTdFdF[gd_] := Module[{st = tkStress[gd], gi = gd["gi"], dF = gd["dF"], kk},
   kk = Table[tkDot2[gd, dF[[ia]], dF[[ib]]], {ia, 4}, {ib, 4}];
   tkTog[Total[(gi . st . gi) kk, 2]]];

(* Killing-spinor integrability: kernel dimension of the stacked 24 x 4 matrices at a point (fixed precision wp) *)
tkChol[gnum_] := Module[{nn = Length[gnum], e = ConstantArray[0, Dimensions[gnum]]},
   Do[e[[ii, ii]] = Sqrt[gnum[[ii, ii]] - Sum[e[[kk, ii]]^2, {kk, ii - 1}]];
    Do[e[[ii, jj]] = (gnum[[ii, jj]] - Sum[e[[kk, ii]] e[[kk, jj]], {kk, ii - 1}])/e[[ii, ii]], {jj, ii + 1, nn}], {ii, nn}];
   e];
tkGam = Module[{s1 = {{0, 1}, {1, 0}}, s2 = {{0, -I}, {I, 0}}, s3 = {{1, 0}, {0, -1}}, id2 = IdentityMatrix[2]},
   {KroneckerProduct[s1, s1], KroneckerProduct[s2, s1], KroneckerProduct[s3, s1], KroneckerProduct[id2, s2]}];
tkKS[gd_, ptExact_] := Module[{pt = SetPrecision[ptExact, wp], gn, gin, e, gL, gU, g2, riem, fM, dfM, pM, cc, sv},
   Block[{$MinPrecision = wp, $MaxPrecision = wp},
    gn = gd["g"] /. pt; gin = gd["gi"] /. pt; e = tkChol[gn];
    gL = Table[Sum[e[[ia, mu]] tkGam[[ia]], {ia, 4}], {mu, 4}];
    gU = Table[Sum[gin[[mu, nu]] gL[[nu]], {nu, 4}], {mu, 4}];
    g2 = Table[(gU[[ia]] . gU[[ib]] - gU[[ib]] . gU[[ia]])/2, {ia, 4}, {ib, 4}];
    riem = gd["riem"] /. pt; fM = (gd["F"] /. pt)/2; dfM = (gd["dF"] /. pt)/2;
    pM = Table[gL[[mu]]/2 + (I/4) Sum[fM[[ia, ib]] g2[[ia, ib]], {ia, 4}, {ib, 4}] . gL[[mu]], {mu, 4}];
    cc = Flatten[Table[(1/4) Sum[riem[[mu, nu, ia, ib]] g2[[ia, ib]], {ia, 4}, {ib, 4}] - I fM[[mu, nu]] IdentityMatrix[4] +
        (I/4) (Sum[dfM[[mu, ia, ib]] g2[[ia, ib]], {ia, 4}, {ib, 4}] . gL[[nu]] - Sum[dfM[[nu, ia, ib]] g2[[ia, ib]], {ia, 4}, {ib, 4}] . gL[[mu]]) +
        pM[[mu]] . pM[[nu]] - pM[[nu]] . pM[[mu]], {mu, 1, 3}, {nu, mu + 1, 4}], 2];
    sv = SingularValueList[cc, Tolerance -> 0]];
   sv = PadRight[sv, 4];
   {Count[sv, s_ /; Abs[s] < tol], ToString[N[sv, 3], CForm]}];  (* kernel dimension (gap read from the printed singular values) *)

(* ------------------------------------------------------------------ 1. Euclidean AdS4: control of the toolkit *)
Print["== Euclidean AdS4 and covariance"];
rnGeo[k_, m_, p_, q_] := Module[{h, uU, gM, aV},
   h = Which[k == 1, 1 - xx^2, k == -1, xx^2 - 1, k == 0, 1];
   uU = rr^2 + k - 2 m/rr + (p^2 - q^2)/(4 rr^2);
   gM = DiagonalMatrix[{uU, 1/uU, rr^2/h, rr^2 h}];      (* coords tau, r, x, phi; Sigma: dx^2/h + h dphi^2, vol dx dphi *)
   aV = {q/rr, 0, 0, p xx};
   tkGeo[{tt, rr, xx, ph}, gM, aV, rr^2]];
gAdS = rnGeo[1, 0, 0, 0];
claim["AdS4: R_abcd = -(g_ac g_bd - g_ad g_bc) and all four Killing spinors (integrability kernel 4)",
  zeroQ[gAdS["riem"] + Table[gAdS["g"][[a, c]] gAdS["g"][[b, d]] - gAdS["g"][[a, d]] gAdS["g"][[b, c]], {a, 4}, {b, 4}, {c, 4}, {d, 4}]] &&
   First[tkKS[gAdS, {rr -> 17/5, xx -> 3/11}]] == 4];
(* covariance of every density under a non-diagonal change of coordinates tau = tau' + phi'/3, r = rho + rho^2/5 *)
Module[{g0, gT, jac, xNew, xOld, sub, gM, aV, d0, d1, pt0, pt1, rho0 = 7/4},
  g0 = rnGeo[1, 1/3, 1/2, 1/5];
  xOld = {tt + ph/3, rr + rr^2/5, xx, ph};
  jac = D[xOld, {{tt, rr, xx, ph}}];
  sub = {tt -> xOld[[1]], rr -> xOld[[2]], xx -> xOld[[3]], ph -> xOld[[4]]};
  gM = Transpose[jac] . (g0["g"] /. sub) . jac; aV = Transpose[jac] . ({1/5/rr, 0, 0, 1/2 xx} /. sub);
  gT = tkGeo[{tt, rr, xx, ph}, gM, aV, (rr^2 /. sub) Det[jac]];
  pt1 = {rr -> rho0, xx -> 3/11, tt -> 0, ph -> 0}; pt0 = {rr -> rho0 + rho0^2/5, xx -> 3/11, tt -> 0, ph -> 0};
  d0 = Append[tkLDterms[g0, tkParts[g0]], tkTdFdF[g0]] /. pt0;
  d1 = Append[tkLDterms[gT, tkParts[gT]], tkTdFdF[gT]] /. pt1;
  claim["covariance: the 11 terms of L_D and T.dF.dF are scalars (non-diagonal coordinate change, exact)",
   Together[d0 - d1] === ConstantArray[0, 12] && Count[d0, 0] == 0]];

(* ------------------------------------------------------------------ 2. Euclidean Romans / RN on S^1 x Sigma_g *)
Print["== RN: U = r^2 + kappa - 2m/r + (P^2 - Q^2)/(4 r^2), F = Q/r^2 dtau dr + P vol(Sigma)"];
rnRes = <||>;
Do[
  gd = rnGeo[k, mm, pp, qq];
  claim["RN kappa=" <> ToString[k] <> ": field equations for generic (m, P, Q), exact", zeroQ[tkEOM[gd]]];
  ks = tkKS[rnGeo[k, 0, k, 7/3], {rr -> 17/5, xx -> 3/11}];
  kc = tkKS[rnGeo[k, 0, k + 1/3, 7/3], {rr -> 17/5, xx -> 3/11}];
  claim["RN kappa=" <> ToString[k] <> ": BPS (m=0, P=kappa) has Killing-spinor kernel; control P=kappa+1/3 has none",
   ks[[1]] >= 1 && kc[[1]] == 0, "kernel " <> ToString[ks[[1]]] <> " sv " <> ks[[2]] <> " | control sv " <> kc[[2]]];
  (* BPS family in terms of r+ (Q = 2 r+^2 + kappa > 0, r+ > 0, r+^2 > -kappa/2) *)
  bps = {mm -> 0, pp -> k, qq -> 2 rp^2 + k};
  uB = Factor[(rr^2 + k + (pp^2 - qq^2)/(4 rr^2)) /. bps];
  beta = Factor[4 Pi/(D[uB, rr] /. rr -> rp)];
  claim["RN kappa=" <> ToString[k] <> ": U(r+) = 0 and smoothness gives beta = 2 pi r+/Q", (uB /. rr -> rp) === 0 && Simplify[beta - 2 Pi rp/(2 rp^2 + k)] === 0];
  pp0 = tkParts[gd];
  terms = Factor[tkLDterms[gd, pp0] /. bps];
  rad = Factor[Integrate[rr^2 #, {rr, rp, Infinity}, Assumptions -> rp > 1] & /@ terms];
  Print["   radial integrals of the 11 terms (times r+^5): ", InputForm[Factor[rp^5 rad]]];
  claim["RN kappa=" <> ToString[k] <> ": integral of sqrt(g) L_D = 0 exactly for every Q (no term vanishes alone)",
   Factor[Total[rad]] === 0 && FreeQ[rad, 0, {1}]];
  claim["RN kappa=" <> ToString[k] <> ": L_D is not zero pointwise", Factor[Total[terms]] =!= 0];
  tdB = Factor[tkTdFdF[gd] /. bps];
  tdR = Factor[Integrate[rr^2 tdB, {rr, rp, Infinity}, Assumptions -> rp > 1]];
  rnRes[k] = <|"beta" -> beta, "TdFdF" -> tdB, "radT" -> tdR, "terms" -> terms, "U" -> uB|>;
  Print["   T.dF.dF = ", tdB, ";  radial integral ", tdR, ";  I_T/Vol(Sigma) = ", Factor[beta tdR]];
  claim["RN kappa=" <> ToString[k] <> ": T.dF.dF = 2 (Q^2 - P^2)(Q^2 + P^2) U/r^10 and its integral depends on Q",
   Factor[tkTdFdF[gd] - 2 (qq^2 - pp^2) (qq^2 + pp^2) (rr^2 + k - 2 mm/rr + (pp^2 - qq^2)/(4 rr^2))/rr^10] === 0 &&
    Factor[D[beta tdR, rp]] =!= 0];
  , {k, {1, 0, -1}}];
claim["RN closed forms: I_T/Vol(Sigma) for kappa = 1, 0, -1",
  Factor[rnRes[1]["beta"] rnRes[1]["radT"] - 64 Pi (1 + rp^2) (5 + 14 rp^2) (1 + 2 rp^2 + 2 rp^4)/(315 rp^4 (1 + 2 rp^2))] === 0 &&
   Factor[rnRes[0]["beta"] rnRes[0]["radT"] - 128 Pi rp^2/45] === 0 &&
   Factor[rnRes[-1]["beta"] rnRes[-1]["radT"] - 64 Pi (rp^2 - 1) (14 rp^2 - 5) (1 - 2 rp^2 + 2 rp^4)/(315 rp^4 (2 rp^2 - 1))] === 0];
(* controls for the D-term *)
Module[{gd = rnGeo[1, mm, pp, qq], pp0, t816, tNB, iNB},
  pp0 = tkParts[gd];
  t816 = Factor[Total[tkLDterms[gd, pp0, 817/816]] /. {mm -> 0, pp -> 1, qq -> 2 rp^2 + 1}];
  claim["control: coefficient 816 -> 817 gives a non-zero integral on BPS RN (kappa=1)",
   Factor[Integrate[rr^2 t816, {rr, rp, Infinity}, Assumptions -> rp > 1]] =!= 0];
  (* non-BPS: kappa = 1, P = 1, m = 1/2, r+ = 1 => Q^2 = 5 *)
  tNB = Total[tkLDterms[gd, pp0]] /. {mm -> 1/2, pp -> 1, qq -> Sqrt[5]};
  iNB = Integrate[rr^2 Factor[tNB], {rr, 1, Infinity}];
  claim["control: non-BPS RN (kappa=1, P=1, m=1/2, Q^2=5, r+=1) gives a non-zero integral of L_D", NumericQ[iNB] && Abs[N[iNB]] > 1,
   "radial integral " <> ToString[N[iNB, 10], InputForm]]];
(* boundary terms: one total derivative used in the reduction, and fall-offs at large r *)
Module[{gd = rnGeo[1, 0, 1, qq], pp0, aP, aM, tdv, bdy},
  pp0 = tkParts[gd]; aP = tkDot2[gd, pp0["Fp"], pp0["Fp"]]; aM = tkDot2[gd, pp0["Fm"], pp0["Fm"]];
  tdv = Factor[(tkVdot[gd, tkGrad[gd, aP], tkGrad[gd, aM]] + aM tkLap[gd, aP]) /. qq -> 2 rp^2 + 1];
  bdy = Factor[(gd["sg"] gd["gi"][[2, 2]] aM D[aP, rr]) /. qq -> 2 rp^2 + 1];
  claim["integration by parts: integral of sqrt(g)(dA.dAbar + Abar Box A) = 0 on BPS RN; boundary current ~ r^-5, zero at r+",
   Factor[Integrate[rr^2 tdv, {rr, rp, Infinity}, Assumptions -> rp > 1]] === 0 && Limit[rr^4 bdy, rr -> Infinity] === 0 &&
    (bdy /. rr -> rp) === 0]];
Do[Module[{lead = Limit[rr^6 rr^2 Total[rnRes[k]["terms"]], rr -> Infinity], leadT = Limit[rr^6 rr^2 rnRes[k]["TdFdF"], rr -> Infinity]},
   claim["fall-off kappa=" <> ToString[k] <> ": sqrt(g) L_D and sqrt(g) T.dF.dF are O(r^-6) at large r",
    FreeQ[{lead, leadT}, rr | Infinity | DirectedInfinity], "r^6 sqrt(g) L_D -> " <> ToString[Factor[lead], InputForm] <>
     ", r^6 sqrt(g) TdFdF -> " <> ToString[Factor[leadT], InputForm]]], {k, {1, 0, -1}}];

(* ------------------------------------------------------------------ 3. AdS-Taub-NUT, SU(2) x U(1) *)
Print["== AdS-Taub-NUT (BCHR SU(2)xU(1)): s = (b^2+1)/(4b), sqrt(4s^2-1) = (b^2-1)/(2b)"];
tnGeo[b_] := Module[{s, om, gM, s3, kq},
   s = (b^2 + 1)/(4 b); kq = (b^2 - 1)/(2 b);
   om = (rr - s)^2 (1 + (rr - s) (rr + 3 s));
   s3 = {0, 0, xx, 1};                                    (* coords r, x = cos theta, phi, psi; sigma3 = dpsi + x dphi *)
   gM = DiagonalMatrix[{(rr^2 - s^2)/om, (rr^2 - s^2)/(1 - xx^2), (rr^2 - s^2) (1 - xx^2), 0}] + 4 s^2 om/(rr^2 - s^2) Outer[Times, s3, s3];
   tkGeo[{rr, xx, ph, ps}, gM, 2 s (rr - s)/(rr + s) kq s3, 2 s (rr^2 - s^2)]];
gd = tnGeo[bb];
claim["TN: sqrt(g)^2 = det g and the field equations hold, exact in b", zeroQ[Det[gd["g"]] - gd["sg"]^2] && zeroQ[tkEOM[gd]]];
pp0 = tkParts[gd];
claim["TN: F and W have one chirality (F- = W- = 0, F+ and W+ non-zero), so T_ab = 0",
  zeroQ[pp0["Fm"]] && zeroQ[pp0["Wm"]] && !zeroQ[pp0["Fp"]] && !zeroQ[pp0["Wp"]] && zeroQ[tkStress[gd]]];
claim["TN: L_D = 0 and T.dF.dF = 0 pointwise", zeroQ[tkLDterms[gd, pp0]] && zeroQ[tkTdFdF[gd]]];
ks = tkKS[gd /. bb -> 3, {rr -> 17/5, xx -> 3/11}];
claim["TN (b=3): Killing-spinor integrability kernel", ks[[1]] >= 1, "kernel " <> ToString[ks[[1]]] <> " sv " <> ks[[2]]];

(* ------------------------------------------------------------------ 4. U(1) x U(1) squashed sphere *)
Print["== U(1)xU(1) squashed sphere (BCHR, gauge field re-derived from their (Psi, Phi) form)"];
uuGeo[s_, aV_] := Module[{f1, f2, gM},
   f1 = (yy^2 - xx^2)/((xx^2 - 1) (s^2 - xx^2)); f2 = (yy^2 - xx^2)/((yy^2 - 1) (yy^2 - s^2));
   gM = DiagonalMatrix[{f1, f2, (xx^2 - 1) (yy^2 - 1)/(s^2 - 1), (s^2 - xx^2) (yy^2 - s^2)/(s^2 (s^2 - 1))}];
   tkGeo[{xx, yy, p1, p2}, gM, aV, (yy^2 - xx^2)/(s (s^2 - 1))]];
gd = uuGeo[ss, {0, 0, -ss (1 + xx yy), ss^2 + xx yy}/(ss (xx + yy))];
gbad = uuGeo[ss, {0, 0, -(1 + xx yy), ss^2 + xx yy}/(xx + yy)];
claim["UU: field equations hold with W = ((s^2+xy) dphi2 - s(1+xy) dphi1)/(s(x+y)); the printed BCHR form (no factors of s) fails",
  zeroQ[Det[gd["g"]] - gd["sg"]^2] && zeroQ[tkEOM[gd]] && !zeroQ[tkEOM[gbad]]];
pp0 = tkParts[gd];
claim["UU: Weyl = 0 (Euclidean AdS4), F+ = 0, F- non-zero, T_ab = 0", zeroQ[gd["W"]] && zeroQ[pp0["Fp"]] && !zeroQ[pp0["Fm"]] && zeroQ[tkStress[gd]]];
claim["UU: L_D = 0 and T.dF.dF = 0 pointwise", zeroQ[tkLDterms[gd, pp0]] && zeroQ[tkTdFdF[gd]]];
ks = tkKS[gd /. ss -> 3, {xx -> 7/5, yy -> 17/4}];
claim["UU (s=3): Killing-spinor integrability kernel", ks[[1]] >= 1, "kernel " <> ToString[ks[[1]]] <> " sv " <> ks[[2]]];

(* ------------------------------------------------------------------ 5. supersymmetric Euclidean Kerr-Newman *)
Print["== Kerr-Newman (BCHR, Euclidean; coordinates tau, R = r + 2 m sinh^2 delta, x = cos theta, phi; t = e^(2 delta))"];
knGeo[tE_, al_, m_] := Module[{sh2, ch2, s2, xi, rS, vV, dR, dTh, sn2, gM, oneA, oneB},
   sh2 = (tE - 1/tE)/2; ch2 = (tE + 1/tE)/2; s2 = (ch2 - 1)/2;
   xi = 1 + al^2; rS = RR - 2 m s2;
   vV = RR^2 - al^2 xx^2; dR = rS^2 - al^2 - 2 m rS + RR^2 (RR^2 - al^2); dTh = 1 + al^2 xx^2; sn2 = 1 - xx^2;
   oneA = {1, 0, 0, al sn2/xi}; oneB = {al, 0, 0, -(RR^2 - al^2)/xi};
   gM = dR/vV Outer[Times, oneA, oneA] + dTh sn2/vV Outer[Times, oneB, oneB] + DiagonalMatrix[{0, vV/dR, vV/(dTh sn2), 0}];
   <|"geo" -> tkGeo[{tt, RR, xx, ph}, gM, 2 I m sh2 RR/vV oneA, vV/xi], "Dr" -> dR|>];
gd = knGeo[3, 2/7, 3/5]["geo"];
claim["KN: sqrt(g)^2 = det g, and field equations at a point for generic (non-BPS) parameters, exact",
  zeroQ[Det[gd["g"]] - gd["sg"]^2] && zeroQ[tkEOM[gd] /. {RR -> 17/5, xx -> 3/11}]];
xInt[e_] := Module[{ap = Apart[Together[e], xx]}, Total[Integrate[#, {xx, -1, 1}, Assumptions -> RR > 1/2] & /@ If[Head[ap] === Plus, List @@ ap, {ap}]]];
rInt[e_, rp_] := Quiet[NIntegrate[e, {RR, rp, Infinity}, WorkingPrecision -> 50, PrecisionGoal -> 40, MaxRecursion -> 50],
   {NIntegrate::slwcon, NIntegrate::eincr}];
(* omega = beta (1 + i Omega)/(2 pi i), Omega = horizon angular velocity relative to the boundary (Euclidean frame) *)
knOmega[tE_, al_, Rp_, m0_, kk_] := Module[{g = kk["geo"]["g"], beta, omH, omInf},
   beta = 4 Pi (Rp^2 - al^2)/(D[kk["Dr"], RR] /. RR -> Rp);
   omH = Together[-g[[1, 4]]/g[[4, 4]] /. RR -> Rp]; omInf = Limit[Together[-g[[1, 4]]/g[[4, 4]]], RR -> Infinity];
   {beta, Together[beta (1 + I (omH - omInf))/(2 Pi I)]}];
knIT[tE_, Rp_] := Module[{al = 2 I/(tE^2 - 1), m0, kk},     (* BPS: I_T including 2 pi beta, and omega *)
   m0 = First[mm /. Solve[(knGeo[tE, al, mm]["Dr"] /. RR -> Rp) == 0, mm]];
   kk = knGeo[tE, al, m0];
   With[{bo = knOmega[tE, al, Rp, m0, kk]}, {2 Pi bo[[1]] rInt[xInt[kk["geo"]["sg"] tkTdFdF[kk["geo"]]], Rp], bo[[2]]}]];
knRun[tE_, al_, Rp_] := Module[{m0, kk, gd, pp0, terms, sg, iD, iScale, iT, beta, om, sh2, ch2},
   m0 = First[mm /. Solve[(knGeo[tE, al, mm]["Dr"] /. RR -> Rp) == 0, mm]];
   kk = knGeo[tE, al, m0]; gd = kk["geo"]; sg = gd["sg"];
   pp0 = tkParts[gd]; terms = tkLDterms[gd, pp0];
   iD = rInt[xInt[sg Total[terms]], Rp]; iScale = rInt[xInt[sg terms[[5]]], Rp];
   iT = rInt[xInt[sg tkTdFdF[gd]], Rp];
   {beta, om} = knOmega[tE, al, Rp, m0, kk];
   <|"m" -> m0, "geo" -> gd, "ID" -> iD, "scale" -> iScale, "IT" -> 2 Pi beta iT, "beta" -> beta, "omega" -> om|>];
knPts = {{3, 2/3}, {5/2, 7/5}};
Do[Module[{tE = pt[[1]], Rp = pt[[2]], al, res, ks, kc},
   al = 2 I/(tE^2 - 1);
   res = knRun[tE, al, Rp];
   ks = tkKS[res["geo"], {RR -> 17/5, xx -> 3/11}];
   kc = tkKS[knGeo[tE, 11 al/10, res["m"]]["geo"], {RR -> 17/5, xx -> 3/11}];
   sh2 = (tE - 1/tE)/2; ch2 = (tE + 1/tE)/2;
   claim["KN t=" <> ToString[tE, InputForm] <> ", R+=" <> ToString[Rp, InputForm] <> ": omega = beta(1 + i Omega)/(2 pi i) equals (cosh 2d - 2 sinh 2d)/(cosh 2d - 2i R+ sinh 2d) (BCHR eq. omUpsdef with i -> -i, the other root m)",
    Together[res["omega"] - (ch2 - 2 sh2)/(ch2 - 2 I Rp sh2)] === 0];
   claim["KN t=" <> ToString[tE, InputForm] <> ", R+=" <> ToString[Rp, InputForm] <> ": BPS (alpha = 2i/(t^2-1), Delta_r(R+)=0) has Killing-spinor kernel; control alpha*11/10 none",
    ks[[1]] >= 1 && kc[[1]] == 0, "m = " <> ToString[res["m"], InputForm] <> ", sv " <> ks[[2]] <> " | control " <> kc[[2]]];
   claim["KN t=" <> ToString[tE, InputForm] <> ", R+=" <> ToString[Rp, InputForm] <> ": integral of sqrt(g) L_D = 0 (relative to the integral of the -816 term alone)",
    NumericQ[res["ID"]] && Abs[res["ID"]] < tol Abs[res["scale"]],
    "I = " <> ToString[N[res["ID"], 3], InputForm] <> ", -816 term alone " <> ToString[N[res["scale"], 12], InputForm]];
   claim["KN t=" <> ToString[tE, InputForm] <> ", R+=" <> ToString[Rp, InputForm] <> ": integral of sqrt(g) T.dF.dF (times 2 pi beta) is non-zero",
    NumericQ[res["IT"]] && Abs[res["IT"]] > 10^-3,
    "omega = " <> ToString[res["omega"], InputForm] <> ", beta = " <> ToString[N[res["beta"], 15], InputForm] <>
     ", I_T = " <> ToString[N[res["IT"], 15], InputForm]]], {pt, knPts}];
Module[{tE = 3, Rp = 2/3, res},
  res = knRun[tE, (11/10) 2 I/(tE^2 - 1), Rp];
  claim["control: non-BPS KN (alpha = (11/10) 2i/(t^2-1), t=3, Delta_r(R+=2/3)=0) gives a non-zero integral of L_D",
   NumericQ[res["ID"]] && Abs[res["ID"]] > 10^-3 Abs[res["scale"]], "I = " <> ToString[N[res["ID"], 10], InputForm]]];
(* is I_T a holomorphic function of omega on the BPS family?  d I ^ d omega = 0 would say so (central differences, h = 10^-12) *)
Module[{h = 10^-12, tE = 3, Rp = 2/3, tp, tm, rpl, rmi, jac, sc},
  tp = knIT[tE + h, Rp]; tm = knIT[tE - h, Rp]; rpl = knIT[tE, Rp + h]; rmi = knIT[tE, Rp - h];
  jac = ((tp[[1]] - tm[[1]]) (rpl[[2]] - rmi[[2]]) - (rpl[[1]] - rmi[[1]]) (tp[[2]] - tm[[2]]))/(4 h^2);
  sc = Abs[(tp[[1]] - tm[[1]]) (rpl[[2]] - rmi[[2]])/(4 h^2)];
  claim["KN: I_T is not a function of omega alone on the BPS family (dI_T ^ d omega != 0 at t=3, R+=2/3)",
   NumericQ[jac] && Abs[jac] > 10^-3 sc, "Jacobian " <> ToString[N[jac, 8], InputForm] <> ", scale " <> ToString[N[sc, 8], InputForm]]];

Print[pass, " PASS, ", fail, " FAIL  (", pass + fail, " of ", expected, " checks ran)   wall ", Round[AbsoluteTime[] - tStart], " s"];
If[fail > 0 || pass + fail != expected, Exit[1]];
