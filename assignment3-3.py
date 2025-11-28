import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt('house_prices.txt', delimiter=',')
size = data[:, 0]      
price = data[:, 2]     


plt.figure()
plt.scatter(size, price)
plt.xlabel('House Size')
plt.ylabel('Price')
plt.title('House Prices vs Size')
plt.show()

n = len(size)
X = np.column_stack([np.ones(n), size])   
y = price


# J(w) = 1/(2n) * sum_i (h_w(x^(i)) - y^(i))^2
def J(w):
    h = X @ w
    return 0.5 * np.mean((h - y) ** 2)

def grad_J(w):
    h = X @ w
    return (1.0 / n) * (X.T @ (h - y))


def gradient_descent(w_start, alpha, iters):
    w = w_start.copy()
    path = [w.copy()]
    for _ in range(iters):
        w = w - alpha * grad_J(w)
        path.append(w.copy())
    return np.array(path)


w0_vals = np.linspace(-2e5, 4e5, 100)
w1_vals = np.linspace(-100, 400, 100)
W0, W1 = np.meshgrid(w0_vals, w1_vals)
J_grid = np.zeros_like(W0)
for i in range(W0.shape[0]):
    for j in range(W0.shape[1]):
        J_grid[i, j] = J(np.array([W0[i, j], W1[i, j]]))

w_init = np.array([0.0, 0.0])
alpha = 1e-8         
iters = 1000
path = gradient_descent(w_init, alpha, iters)
w_gd = path[-1]

plt.figure()
plt.contour(W0, W1, J_grid, 30)
plt.plot(path[:, 0], path[:, 1], 'ro-')
plt.xlabel('w0')
plt.ylabel('w1')
plt.title('J(w) with gradient descent path')
plt.show()

print("gradient descent w:", w_gd)


w_closed = np.linalg.inv(X.T @ X) @ (X.T @ y)
print("closed-form w:", w_closed)
print("||w_gd - w_closed||:", np.linalg.norm(w_gd - w_closed))


