import numpy as np

print('Enter dimension: ')
n = int(input())

d = 0
arr = 0
lim = 10

while d == 0:
    arr = np.random.randint(0-lim+1, lim, (n, n))
    arr += arr.T
    d = np.linalg.det(arr)
   
e_vals, e_vecs = np.linalg.eig(arr)

#print('random array: ')
#print(arr)

#print('eigen values:')
#print(e_vals)

#print('eigen vectors:')
#print(e_vecs)

arr_temp = np.matmul( np.matmul(e_vecs, np.diag(e_vals)), np.linalg.inv(e_vecs))

#print(arr_temp)
print(np.allclose(arr, arr_temp))




