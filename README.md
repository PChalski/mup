# Black–Scholes w PyMPDATA: call vs motyl (butterfly)

Porównanie rozwiązania numerycznego równania Blacka–Scholesa (MPDATA, pakiet
[PyMPDATA](https://pypi.org/project/PyMPDATA/)) z rozwiązaniem analitycznym dla dwóch wypłat:

- **call** $V_1 = \max(S-K_1, 0)$ — rośnie liniowo,
- **motyl** $V_2 = \max(S-K_1,0) - 2\max(S-K_2,0) + \max(S-K_3,0)$ — płaski poza $[K_1,K_3]$.

Warunki brzegowe: motyl → `Extrapolated` (zerowy gradient), call → Dirichlet $S_{\max}-Ke^{-r\tau}$.

## Pliki

```
bs_solver.py     # solver (klasa BlackScholesIntegrator), wypłaty, wzór analityczny, siatka
bs_raport.ipynb   # wykresy i sprawozdanie (Quarto)
requirements.txt
.github/workflows/report.yml
```

## Uruchomienie

```powershell
pip install -r requirements.txt
jupyter notebook bs_raport.ipynb
```

## Sprawozdanie

`quarto render bs_raport.ipynb` liczy wszystko od nowa i tworzy `bs_raport.pdf` (2 strony A4).
Na GitHubie workflow `report` robi to przy każdym pushu i zapisuje PDF jako artefakt
`raport-<commit>`; w PDF jest data obliczeń, a wersję kodu wskazuje artefakt.

## Kluczowy wynik

Parametry: $\sigma=0.3$, $r=0.05$, $T=1$, $K=(60,100,140)$, siatka 512 punktów.

| wielkość | call (Dirichlet) | motyl (Extrapolated) |
|---|---|---|
| błąd $L_\infty$ | $4.3\cdot 10^{-4}$ | $4.7\cdot 10^{-4}$ |
| rząd zbieżności w $n_x$ | ~1.7 | ~2.2 |

- Superpozycja $V_2 = C(K_1)-2C(K_2)+C(K_3)$ zachodzi z dokładnością $\sim 10^{-3}$
  (MPDATA jest schematem nieliniowym).
- Motyl liczony wprost (1 symulacja) jest ~3× szybszy niż przez 3 osobne cally.
