
import os
import numpy as np

import pynvdla

#####

pid = os.getpid()

dbgcfg = os.path.join(os.path.dirname(__file__), '..', 'specs', 'debug4096_int8.yaml')

if not os.path.isfile(dbgcfg):
    print(f'Configuration File {dbgcfg} does not exists')
    raise Exception('DEBUG FAILED')

print(f'\n-I: NVDLASIM Debug')
print(f'-I: PID = {pid}')
print(f'-I: Debug Config = {dbgcfg}')

#####

while(True):
    leaknvdla = pynvdla.nvdla(dbgcfg)
    Frelu = np.random.randint(-10,10,(1,32,4,4), dtype=np.int64)
    Orelu = leaknvdla.relu(Frelu)
    if((Frelu.shape == Orelu.shape) and ((Frelu==Orelu).all())):
        print('match')
    else:
        print('don\'t  match')