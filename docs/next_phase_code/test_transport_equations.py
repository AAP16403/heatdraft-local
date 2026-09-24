import math
from transport_equations import *  # noqa: F401,F403
assert abs(water_viscosity_pa_s(298.15)-8.9e-4)/8.9e-4 < 0.02
D=stokes_einstein(0.4e-9); print('D',D); assert 5.5e-10<D<6.7e-10
print('debye 10mM', debye_length_nm(10)); assert abs(debye_length_nm(10)-3.04)<0.1
print('DD 0.3',dechadilok_deen(0.3)); print('DD 0.9',dechadilok_deen(0.9))
phi,kd,kc=dechadilok_deen(0.95); assert kd<0.2
print('donnan co',donnan_partition(-1,-50,10), 'counter',donnan_partition(1,-50,10))
assert abs(donnan_partition(-1,-20,10)-(math.sqrt(2)-1))<1e-9
print('SKK', skk_rejection(0.95,1.0,1.0)); assert abs(skk_rejection(0.95,1,1)-0.482)<0.005
print('Robs', observed_rejection(0.9, 2e-5, 2e-5)); assert observed_rejection(0.9,2e-5,2e-5)<0.9
sp=site_speciation([(2.2,'acid'),(9.4,'base')],7.0); print('glycine',sp)
assert abs(sp['z_mean'])<0.01 and sp['f_zwitterion']>0.99 and sp['z_site_sq']>1.98
sp=site_speciation([(4.9,'acid')],7.0); print('ibuprofen',sp); assert sp['z_mean']<-0.99 and sp['f_zwitterion']==0
sig=grahame_charge_density(-30,10); X=volume_charge_from_surface(sig,0.4e-9); print('sigma',sig,'X mol/m3',X)
lp = 8*LMH_TO_M_S/1e5; dx=dx_over_eps_from_lp(0.4e-9, lp); print('dx/eps um', dx*1e6)
print('DSPM neutral lam .6', dspm_neutral_rejection(0.6, 10*LMH_TO_M_S*5, 6e-10, dx))
print('HL', hayduk_laudie_cm2_s(150))
print('born', born_partition(1.0, 0.3e-9, 40))
print('ALL OK')
