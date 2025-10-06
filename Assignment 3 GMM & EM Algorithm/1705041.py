import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation as anim
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA



class Gaussian_Mixture_Model:
  def __init__(self, n, data, tolerance=1e-3, init_prec=1e-6, max_it=100):
    self.n = n
    self.data = data 
    self.tolerance = tolerance
    self.init_prec = init_prec
    self.max_it = max_it
    # print('Initiate: ')
    # print("Component: ", n, "Init_precision:", init_prec, "Tolerance:", tolerance, "Iteration:", max_it,"Data_shape:", data.shape)

  def fit(self, Data):
    n_smp, n_feat = Data.shape
    self.covar = self.init_prec * np.identity(n_feat)
    self.means = np.random.randn(self.n, n_feat)
    self.covars = np.array([ np.eye(n_feat) for _ in range(0, self.n, 1) ])
    self.weights = np.ones(self.n)/self.n

    self.resps = np.zeros((n_smp, self.n))
    log_likelihoods = []

    for i in range(self.max_it):
      for k in range(self.n):
        self.resps[:, k] = self.weights[k] * self.multivariate_normal(Data, self.means[k], self.covars[k])
      self.resps /=  np.sum(self.resps, axis=1, keepdims=True)

      for k in range(self.n):
        num_k = np.sum(self.resps[:, k])
        self.means[k] = 1.0 * np.sum(self.resps[:, k][:, np.newaxis] * Data, axis=0) / num_k
        self.covars[k] = 1.0 * np.dot((self.resps[:, k][:, np.newaxis] * (Data - self.means[k])).T, (Data - self.means[k])) / num_k
        self.weights[k] = 1.0 * num_k / n_smp

      log_likelihood = self.log_likelihood(Data)
      log_likelihoods.append(log_likelihood)

      if i > 0 and np.abs(log_likelihoods[-1] - log_likelihoods[-2]) < self.tolerance: break
    return log_likelihoods

  def fit_for_graph(self, Data):
    n_smp, n_feat = self.data.shape
      
    for k in range(self.n):
      self.resps[:, k] = self.weights[k] * self.multivariate_normal(Data, self.means[k], self.covars[k])
    self.resps /=  np.sum(self.resps, axis=1, keepdims=True)

    for k in range(self.n):
      num_k = np.sum(self.resps[:, k])
      self.means[k] = 1.0 * np.sum(self.resps[:, k][:, np.newaxis] * Data, axis=0) / num_k
      self.covars[k] = 1.0 * np.dot((self.resps[:, k][:, np.newaxis] * (Data - self.means[k])).T, (Data - self.means[k])) / num_k
      self.weights[k] = 1.0 * num_k / n_smp

  def plot(self):
    fig, ax = plt.subplots()
    X, Y = np.mgrid[self.data[:, 0].min():self.data[:, 0].max():.01, self.data[:, 1].min():self.data[:, 1].max():.01]

    pos = np.empty(X.shape + (2,))
    pos[:, :, 0] = X
    pos[:, :, 1] = Y

    # print(X[0], Y[0])
    # print(X[1], Y[1])
    # print(X.shape, Y.shape, pos.shape)

    n_smp, n_feat = self.data.shape
    self.covar = self.init_prec * np.identity(n_feat)
    self.means = np.random.randn(self.n, n_feat)
    self.covars = np.array([ np.eye(n_feat) for _ in range(0, self.n, 1) ])
    self.weights = np.ones(self.n)/self.n

    self.resps = np.zeros((n_smp, self.n))

    def animation_function(i):
      self.fit_for_graph(self.data)
      ax.clear()
      plt.scatter(self.data[:, 0], self.data[:, 1], color='#BB68E3')
      for k in range(self.n):
        rv = multivariate_normal(mean=self.means[k], cov=self.covars[k])
        plt.contour(X, Y, rv.pdf(pos))

    animation = anim(fig, animation_function, frames=range(self.max_it), repeat=False)
    plt.xlabel("Data Points")
    plt.ylabel("Gaussian Distributions")
    plt.title("Gaussian Mixture Model")
    plt.show()
    animation.save('GMM.gif', writer='imagemagick', fps=10)

  def multivariate_normal(self, arr, mean, covariance):
    arr = arr - mean
    covariance = covariance + self.covar * np.eye(covariance.shape[0])
    return (1.0 / np.sqrt((2 * np.pi)**arr.shape[1] * np.linalg.det(covariance))) * np.exp(-0.5 * np.sum(arr @ np.linalg.inv(covariance) * arr, axis=1))
 
  def log_likelihood(self, arr):
    log_likelihood = 0
    for k in range(self.n):
      log_likelihood += self.weights[k] * self.multivariate_normal(arr, self.means[k], self.covars[k])
    return np.sum(np.log(log_likelihood))




	
# data = np.loadtxt('data2D.txt')
# data = np.loadtxt('data3D.txt')
data = np.loadtxt('data6D.txt')

# print(data)

if data.shape[1] > 2:
  pca = PCA(n_components=2)
  data = pca.fit_transform(data)

# print("Pca fitted data: ")
# print(data)



logs = []
k_final = -1
strt = 1
end = 10

for k in range(strt, end+1, 1):
  model = Gaussian_Mixture_Model(n=k, data=data)
  log_likelihood = model.fit(data)
  logs.append((k, log_likelihood[-1]))

plt.plot(list(x[0] for x in logs), list(x[1] for x in logs), marker='o', color='b')
plt.xlabel('Number of Clusters')
plt.ylabel('Loog Likelihood')
plt.show()



for k in range(1, len(logs)):
  if logs[k-1][1]>logs[k][1]:
    k_final = logs[k-1][0]
    break

if k_final == -1: k_final = end

# print(logs)
print('K_star: ', k_final)



gmm = Gaussian_Mixture_Model(n=k_final, data=data)
gmm.fit(data)
gmm.plot()