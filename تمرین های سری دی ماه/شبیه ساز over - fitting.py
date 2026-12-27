"""Polynomial regression and L2 shrinkage (Ridge).
Install: pip install numpy matplotlib
Run: python regularization_simulation.py
Objective: ||Xw-y||^2 + lambda*||w[1:]||^2 (intercept unpenalized).
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
DEGREE = 9
LAMBDAS = [0, 1e-6, 1e-4, 1e-2, 0.1, 1, 10, 100]
OUT = Path(__file__).resolve().parent / 'regularization_output'

def true_function(x):
    return np.sin(2*np.pi*x)

def design(x, degree):
    # Scale the input to [-1, 1] for numerical stability.
    return np.vander(2*np.asarray(x)-1, N=degree+1, increasing=True)

def fit(x, y, degree, lam=0):
    X = design(x, degree)
    D = np.eye(degree+1)
    D[0, 0] = 0
    # Equivalent to (X.T @ X + lam*D)^(-1) @ X.T @ y,
    # but augmented least squares avoids explicit matrix inversion.
    A = np.vstack((X, np.sqrt(lam)*D))
    b = np.concatenate((y, np.zeros(degree+1)))
    return np.linalg.lstsq(A, b, rcond=None)[0]

def predict(x, w):
    return design(x, len(w)-1) @ w

def mse(y, p):
    return float(np.mean((y-p)**2))

def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    x_train = np.linspace(0, 1, 12)
    y_train = true_function(x_train) + rng.normal(0, .25, len(x_train))
    x_val = rng.uniform(0, 1, 60)
    y_val = true_function(x_val) + rng.normal(0, .25, len(x_val))
    x_test = rng.uniform(0, 1, 200)
    y_test = true_function(x_test) + rng.normal(0, .25, len(x_test))
    grid = np.linspace(0, 1, 500)
    rows = []
    weights = {}
    for degree, lam in [(1,0), (3,0)] + [(DEGREE,l) for l in LAMBDAS]:
        w = fit(x_train, y_train, degree, lam)
        weights[degree,lam] = w
        rows.append(dict(degree=degree, lambda_=lam,
            train_mse=mse(y_train,predict(x_train,w)),
            validation_mse=mse(y_val,predict(x_val,w)),
            test_mse=mse(y_test,predict(x_test,w)),
            weight_norm=float(np.linalg.norm(w[1:])),
            objective=float(np.sum((y_train-predict(x_train,w))**2)+lam*np.sum(w[1:]**2))))
    best = min((r for r in rows if r['degree']==DEGREE and r['lambda_']>0), key=lambda r:r['validation_mse'])
    lam = best['lambda_']
    with (OUT/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (OUT/'weights.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['degree','lambda','coefficient_index','weight'])
        for (d,l),w in weights.items():
            writer.writerows((d,l,i,v) for i,v in enumerate(w))
    print('Degree | Lambda | Train MSE | Validation MSE | Test MSE | Weight norm')
    for r in rows:
        print(f"{r['degree']:6d} | {r['lambda_']:8g} | {r['train_mse']:9.5f} | {r['validation_mse']:14.5f} | {r['test_mse']:8.5f} | {r['weight_norm']:10.5f}")
    print(f'\nBest positive lambda (validation): {lam:g}')
    print('Optimal Ridge weights:',weights[DEGREE,lam])
    for filename, models in [('polynomial_regression',[(1,0),(3,0),(DEGREE,0)]),('ridge_comparison',[(DEGREE,0),(DEGREE,lam)])]:
        fig,ax=plt.subplots(figsize=(9,5))
        ax.scatter(x_train,y_train,label='Training data'); ax.plot(grid,true_function(grid),'--',label='True function')
        for d,l in models:
            ax.plot(grid,predict(grid,weights[d,l]),label=f'Degree {d}, lambda={l:g}')
        ax.set(xlabel='x',ylabel='y',title=filename.replace('_',' ').title()); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/(filename+'.png'),dpi=180)
    ridge_rows=[r for r in rows if r['degree']==DEGREE and r['lambda_']>0]
    for filename,keys,ylabel in [('regularization_errors',['train_mse','validation_mse','test_mse'],'MSE'),('weight_shrinkage',['weight_norm'],'L2 norm (excluding intercept)')]:
        fig,ax=plt.subplots(figsize=(8,5))
        for key in keys:
            ax.semilogx([r['lambda_'] for r in ridge_rows],[r[key] for r in ridge_rows],marker='o',label=key)
        ax.axvline(lam,linestyle='--',label='Selected lambda'); ax.set(xlabel='Lambda',ylabel=ylabel,title=filename.replace('_',' ').title()); ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/(filename+'.png'),dpi=180)
    print('Results saved to:',OUT)
    plt.show()

if __name__ == '__main__':
    main()
