def linear_equation(coef, x):
    res = coef[0]
    for i in range(len(x)):
        res += coef[i+1]*x[i]
    return res