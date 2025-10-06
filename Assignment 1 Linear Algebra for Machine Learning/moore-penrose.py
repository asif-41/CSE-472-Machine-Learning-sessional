import numpy as np

print('Enter dimension: (n x m)')
n = int(input())
m = int(input())

lim = 10
arr = np.random.randint(0-lim+1, lim, (n, m))

U, D, V = np.linalg.svd(arr)
V = V.T

#print('random array: ')
#print(arr)

#print('U, D, V: ')
#print(U)
#print(D)
#print(V)

D_len = np.min(np.array([m,n]))

D_plus = np.zeros((m,n))
D_temp = np.linalg.inv(np.diag(D))
for i in range(0, D_len, 1): D_plus[i, i] = D_temp[i,i]


arr_inv = np.matmul( np.matmul(V, D_plus), U.T)
arr_np_inv = np.linalg.pinv(arr)

#print(arr_inv)
#print(arr_np_inv)
print(np.allclose(arr_inv, arr_np_inv))








