"""One-frame regression and gradient checks. Run inside the build container."""
import os
import subprocess
from pathlib import Path
import struct
import sys

root = Path.cwd()
inputs = root / 'diala_qm_CA-C/schemes/none'
tests = root / 'tests' / sys.argv[1]
tests.mkdir(parents=True, exist_ok=False)
env = {k:v for k,v in os.environ.items() if not k.startswith('GMX_QMMM_')}
env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', GMX_DFTB_CHARGES='1',
           GMX_DFTB_QMMM_GRAD='1', GMX_DFTB_QMMM_GRAD_FULL='1', GMX_DFTB_ENERGY_CORR='1')

def run(name, scheme='none', excl='3', la=None, response=None, version='build', error=None,
        frame=None, variant='1', threads=1, method=None, eps=None):
    d = tests/name
    d.mkdir()
    (d/'dftb_in.hsd').write_text((inputs/'dftb_in.hsd').read_text().replace('../../sk/',str(root/'sk')+'/'))
    options = dict(VARIANT=variant, POT_SCHEME=scheme, GRAD_EXCL=excl, GRAD_LA=la, RESPONSE=response,
                   RESPONSE_METHOD=method, RESPONSE_EPS=eps)
    flags = {'GMX_QMMM_'+k:v for k,v in options.items() if v is not None}
    cmd = [root/version/'bin/gmx','mdrun','-s',inputs/'sp.tpr','-deffnm','run','-ntomp',str(threads),
           '-notunepme','-nsteps','0']
    if frame:
        cmd[3] = frame
    with (d/'out').open('w') as log:
        flags['OMP_NUM_THREADS'] = str(threads)
        flags['LD_LIBRARY_PATH'] = str(root/version/'lib') + ':' + env.get('LD_LIBRARY_PATH','')
        proc = subprocess.run(cmd,env={**env,**flags},cwd=d,stdout=log,stderr=subprocess.STDOUT)
    if error:
        assert proc.returncode and error in (d/'out').read_text(), name
    else:
        assert proc.returncode == 0 and (d/'qm_dftb_energy_corr.xvg').is_file(), name
    print('PASS',name,flush=True)
    return d

def same(a,b):
    for f in ('charges','grad','grad_full','energy_corr'):
        file = 'qm_dftb_'+f+'.xvg'
        if f == 'energy_corr':
            delta = abs(energy(a)-energy(b))
            assert delta < 1e-7, (a,b,delta)
        else:
            assert (a/file).read_bytes() == (b/file).read_bytes(), (a,b,file)
    df = max(abs(x-y) for x,y in zip(forces(a),forces(b)))
    print('MATCH',a.name,b.name,delta,df,flush=True)
    assert df < 1e-5, (a,b,df)

def energy(d):
    return float((d/'qm_dftb_energy_corr.xvg').read_text().split()[-1])

def forces(d):
    trr = (d/'run.trr').read_bytes()
    n = struct.unpack_from('>i',trr,64)[0]
    assert len(trr) == 164 + 48*n, (len(trr), n)
    return struct.unpack_from('>%dd'%(3*n),trr,164+24*n)

def total_energy(d):
    # The TRR forces include the classical force field and virtual-site redistribution.
    with (d/'energy.log').open('w') as log:
        subprocess.run([root/'build/bin/gmx','energy','-f','run.edr','-dp','-o','total.xvg','-xvg','none'],
                       input='Potential\n', text=True, cwd=d, stdout=log, stderr=subprocess.STDOUT,
                       check=True, env=env)
    return float((d/'total.xvg').read_text().split()[-1])

def finite_difference(name, scheme, excl, la, atoms):
    # The fixture has one double-precision TRR frame with box, positions and forces.
    center = run(name+'_center',scheme,excl,la)
    trr = (center/'run.trr').read_bytes()
    # Find the exact coordinate block in a private copy of this double-precision TPR.
    tpr = bytearray((inputs/'sp.tpr').read_bytes())
    coords = trr[164:164+22*24]
    assert tpr.count(coords) == 1
    origin = tpr.index(coords)
    force = forces(center)
    h = 2e-5
    for atom in atoms:
        i = 3*(atom-1)
        offset = origin + i*8
        x = struct.unpack_from('>d',tpr,offset)[0]
        energies = []
        for sign in (-1,1):
            struct.pack_into('>d',tpr,offset,x+sign*h)
            frame = tests/(name+'_%d_%d.tpr'%(atom,sign))
            frame.write_bytes(tpr)
            d = run(frame.stem,scheme,excl,la,frame=frame)
            energies.append(total_energy(d))
        struct.pack_into('>d',tpr,offset,x)
        numeric = (energies[0]-energies[1])/(2*h)
        difference = abs(force[i]-numeric)
        print('FD',name,atom,force[i],numeric,difference,flush=True)
        assert difference < 0.005, (name,atom,difference)

if sys.argv[2:] == ['--response-method']:
    run('invalid', 'CS', method='wrong', error='must be central or forward')
    default = run('default', 'CS')
    central = run('central', 'CS', method='central')
    forward = run('forward', 'CS', method='forward', eps='1e-2')
    same(default, forward)
    assert 'GMX_QMMM_RESPONSE_METHOD = forward, GMX_QMMM_RESPONSE_EPS = 0.01.' in (default/'out').read_text()
    old = run('old_defaults', 'CS', method='central', eps='1e-3')
    assert 'GMX_QMMM_RESPONSE_METHOD = central, GMX_QMMM_RESPONSE_EPS = 0.001.' in (old/'out').read_text()
    for d, method, count in [(central, 'central', 3), (forward, 'forward', 2)]:
        assert 'GMX_QMMM_RESPONSE_METHOD = ' + method in (d/'out').read_text()
        assert (d/'dftb_in.out').read_text().count('iSCC') == count
    assert abs(energy(central) - energy(forward)) < 1e-7
    delta = max(abs(x-y) for x,y in zip(forces(central),forces(forward)))
    assert 0 < delta < 1.0, delta
    for d in [run('off', 'CS', response='off', method='forward'),
              run('matched', 'CS', 'pot', method='forward')]:
        assert (d/'dftb_in.out').read_text().count('iSCC') == 1
    sys.exit(0)

if sys.argv[2:] == ['--openmp']:
    # serial/ contains the stage-one binary and libgromacs built with the same options.
    modes = [(scheme,'pot',None,str(v)) for scheme in ('none','RC','RCD','CS','AMBER') for v in range(1,5)]
    modes.extend(('CS',excl,la,'1') for excl in ('0','1','2','3','BONDED') for la in ('none','MM1','QM1','exclude'))
    legacy = dict(method='central', eps='1e-3')
    for scheme,excl,la,v in modes:
        name = '_'.join([scheme,excl,la or 'auto',v])
        ref = run(name+'_serial',scheme,excl,la,version='serial',variant=v,**legacy)
        for nt in (1, 2, 4):
            d = run(name+'_'+str(nt),scheme,excl,la,variant=v,threads=nt,**legacy)
            de = abs(energy(d)-energy(ref))
            f, fref = forces(d), forces(ref)
            assert len(f) == len(fref)
            df = max(abs(x-y) for x,y in zip(f,fref))
            print('DELTA',name,nt,de,df,flush=True)
            assert de < 1e-6 and df < 1e-4
    sys.exit(0)

for la in ('MM1','QM1','exclude'):
    same(run('ref_'+la,'CS','3',la,version='baseline'),run('new_'+la,'CS','3',la,method='central',eps='1e-3'))
same(run('ref_off','RCD','BONDED','QM1','off','baseline'),run('new_off','RCD','BONDED','QM1','off'))
same(run('unit','none','0','none'),run('all_none','none','pot'))
run('bad_response','CS','pot',response='on',error='GMX_QMMM_RESPONSE=off')
for la in ('MM1','QM1','exclude','pot'):
    run('bad_la_'+la,'CS','pot',la,error='GMX_QMMM_GRAD_LA')
for excl in ('0','1','2','3','BONDED'):
    run('bad_mixed_'+excl,'CS',excl,'pot',error='GMX_QMMM_GRAD_LA')
for scheme in ('none','RC','RCD','CS','AMBER'):
    same(run('implicit_'+scheme,scheme,'pot'),run('explicit_'+scheme,scheme,'pot','none','off'))
run('bad_both','CS','pot','MM1','on',error='GMX_QMMM_RESPONSE=off')
run('full_bonded','CS','BONDED','none')
run('all_cut','CS','pot','none',variant='3')

finite_difference('fd_all','CS','pot',None,[9,15,16])
finite_difference('fd_full','none','3','none',[9,15])
finite_difference('fd_amber','AMBER','pot','none',[15,16])
print('All mode checks passed.',flush=True)
