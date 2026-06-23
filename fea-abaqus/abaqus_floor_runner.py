# -*- coding: mbcs -*-
"""
abaqus_floor_runner.py  --  Phase 1 DoE solver loop for the 2017 F1
flat-floor composite panel (1.8 m x 1.3 m, 6 mm CFRP laminate).

LAUNCH (NOT `abaqus python`):
    abaqus cae noGUI=abaqus_floor_runner.py -- floor_smoke.csv

Reuses the proven framework: build once, apply per row (del+recreate
for layup and material), .sta-based success check, per-row debug log,
crash-safe append + flush + resume, cleanup-on-success-only.

KEY MODEL CHANGE from the macro:
  The macro's `Amp-SmoothRamp` SmoothStepAmplitude is INTENTIONALLY
  NOT created. The Pressure load uses `amplitude=UNSET`, which in a
  static step gives Abaqus's default linear-ramp behaviour (0 -> 1
  over the step). The smooth ramp caused the floor model to misbehave.

Diagnostics go to floor_debug.log. Results append to floor_results.csv.
Resumable: re-running skips run_ids already in the results file.
"""

from abaqus import *
from abaqusConstants import *
from odbAccess import openOdb
import csv, os, sys, math, traceback

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
COL_RUN_ID    = "sample_id"
COL_BATCH_ID  = "batch_id"
COL_LOAD      = "load_Pa"         # Uniform pressure magnitude, Pa.
COL_THICKNESS = "thickness_m"
COL_STRENGTH  = "strength_multiplier"

# Geometry: rectangular flat floor 1.8 m x 1.3 m.
PANEL_P1 = (0.0, 0.0)
PANEL_P2 = (1.8, 1.3)
FACE_CENTROID = (0.9, 0.65, 0.0)   # midpoint of the rectangle
REF_COORD     = (0.9, 0.65, 0.0)   # deflection reference (panel centre)

# Singularity mitigation. DISABLED until the smoke test reveals where
# the Hashin maxima land relative to the two clamped edges. Set
# ROOT_EXCLUSION_M to a non-zero distance and choose ROOT_AXIS /
# ROOT_COORD once we see the location data.
ROOT_EXCLUSION_M = 0.0
ROOT_AXIS        = 0
ROOT_COORD       = 0.0

# Layup + material.
# Total laminate thickness 6 mm, justified by 2017 F1 floor construction
# (~2 mm carbon skin each side + honeycomb core; we model the equivalent
# bending laminate as a 6 mm representative CFRP stack).
N_PLIES = 8
BASELINE_PLY_T   = 0.00075         # 8 x 0.00075 m = 0.006 m baseline
PLY_ORIENTATIONS = (0.0, 45.0, -45.0, 90.0, 90.0, -45.0, 45.0, 0.0)
ELASTIC_LAMINA   = (162000000000.0, 8960000000.0, 0.316,
                    4690000000.0, 4690000000.0, 3973500000.0)
BASELINE_HASHIN  = (2150000000.0, 1250000000.0, 70000000.0,
                    300000000.0, 95000000.0, 95000000.0)

# Step controls (from macro -- maxNumInc=200, NOT 300).
MAX_NUM_INC = 200
INITIAL_INC = 0.01
MIN_INC     = 1e-6
MAX_INC     = 0.1
STABILIZATION_MAG      = 0.0001
ADAPTIVE_DAMPING_RATIO = 0.05

# Mesh.
SEED_SIZE = 0.025

# Load sign. The smoke run with LOAD_SIGN=-1.0 produced POSITIVE U3
# (panel deflected upward) -- which is the opposite of "downforce"
# semantics. Flipped to +1.0: positive pressure pushes the surface
# against its +Z normal -> force in -Z -> panel deflects DOWN. This
# does not change Hashin index magnitudes (laminate is symmetric); it
# only fixes the deflection-direction narrative.
LOAD_SIGN = +1.0

# Edge mask. Matches the macro -- two specific edges form 'Set-EdgeInboard'.
INBOARD_EDGES_MASK = '[#5 ]'

MODEL_NAME   = "Model-1"
PART_NAME    = "FloorPanel"
INST_NAME    = "FloorPanel-1"
LAYUP_NAME   = "Layup-Floor"
MAT_NAME     = "CFRP"
STEP_NAME    = "Step-Load"
LOAD_NAME    = "Load-DownForce"
BC_NAME      = "BC-Edges"
SURF_NAME    = "Surf-TopSkin"
SET_INBOARD  = "Set-EdgeInboard"

RESULTS_PREFIX = "floor_results"   # one results file per input CSV
DEBUG_LOG      = "floor_debug.log"
HASHIN_KEYS  = ("HSNFTCRT", "HSNFCCRT", "HSNMTCRT", "HSNMCCRT")

OUTPUT_COLUMNS = ['run_id', 'batch_id', COL_LOAD, COL_THICKNESS,
                  COL_STRENGTH, 'HSNFTCRT', 'HSNFCCRT', 'HSNMTCRT',
                  'HSNMCCRT', 'U3_max', 'U3_centre', 'status']

# Module-level state set by build_model.
REF_NODE_LABEL = None


# ----------------------------------------------------------------------
# Logging + CSV helpers
# ----------------------------------------------------------------------
def log(msg):
    f = open(DEBUG_LOG, 'a')
    try:
        f.write(str(msg) + '\n')
    finally:
        f.close()


def open_csv(path, mode):
    if sys.version_info[0] >= 3:
        return open(path, mode, newline='')
    return open(path, mode)


def derive_results_filename(batch_file):
    """One results CSV per input batch, so the 10 batches finish as
    floor_results_1.csv .. floor_results_10.csv (to be concatenated
    later). Smoke / pilot / ceiling inputs produce
    floor_results_smoke.csv etc. for the same reason."""
    base = os.path.splitext(os.path.basename(batch_file))[0]
    suffix = base
    if suffix.startswith('floor_'):
        suffix = suffix[len('floor_'):]
    if suffix.startswith('batch_'):
        suffix = suffix[len('batch_'):]
    return '%s_%s.csv' % (RESULTS_PREFIX, suffix)


# ----------------------------------------------------------------------
# Model construction helpers
# ----------------------------------------------------------------------
def create_material(m, hashin_table):
    import material
    m.Material(name=MAT_NAME)
    m.materials[MAT_NAME].Elastic(type=LAMINA, table=(ELASTIC_LAMINA, ))
    m.materials[MAT_NAME].HashinDamageInitiation(table=(hashin_table, ))


def create_layup(p, ply_t):
    import section, regionToolset, part
    faces  = p.faces.getSequenceFromMask(mask=('[#1 ]', ), )
    region = regionToolset.Region(faces=faces)
    layup  = p.CompositeLayup(
        name=LAYUP_NAME, elementType=SHELL, offsetType=MIDDLE_SURFACE,
        symmetric=False, thicknessAssignment=FROM_SECTION)
    layup.Section(preIntegrate=OFF, integrationRule=SIMPSON,
                  thicknessType=UNIFORM, poissonDefinition=DEFAULT,
                  temperature=GRADIENT, useDensity=OFF)
    layup.ReferenceOrientation(orientationType=GLOBAL, localCsys=None,
                               fieldName='', axis=AXIS_3, angle=0.0,
                               additionalRotationType=ROTATION_NONE)
    for i, ang in enumerate(PLY_ORIENTATIONS):
        layup.CompositePly(
            suppressed=False, plyName='Ply-%d' % (i + 1), region=region,
            material=MAT_NAME, thicknessType=SPECIFY_THICKNESS,
            thickness=ply_t, orientationType=SPECIFY_ORIENT,
            orientationValue=ang, axis=AXIS_3, angle=0.0,
            numIntPoints=3, additionalRotationType=ROTATION_NONE,
            additionalRotationField='')


def build_model():
    """Build the flat floor panel once. Order follows the floor macro:
    sketch + part + instance early, then material + layup + mesh, then
    step + BC + load."""
    import section, regionToolset, part, material
    import assembly, step, load, mesh, job

    m = mdb.models[MODEL_NAME]

    # Sketch + part + BaseShell.
    s = m.ConstrainedSketch(name='__profile__', sheetSize=200.0)
    s.rectangle(point1=PANEL_P1, point2=PANEL_P2)
    p = m.Part(name=PART_NAME, dimensionality=THREE_D,
               type=DEFORMABLE_BODY)
    p.BaseShell(sketch=s)
    del m.sketches['__profile__']

    # Assembly + dependent instance (created early, mesh fills in later).
    a = m.rootAssembly
    a.DatumCsysByDefault(CARTESIAN)
    a.Instance(name=INST_NAME, part=p, dependent=ON)
    inst = a.instances[INST_NAME]

    # Surface (top face) and inboard-edge set, identified by mask --
    # captured from the validated macro; stable within one build.
    top_face = inst.faces.getSequenceFromMask(mask=('[#1 ]', ), )
    a.Surface(side1Faces=top_face, name=SURF_NAME)
    inboard_edges = inst.edges.getSequenceFromMask(
        mask=(INBOARD_EDGES_MASK, ), )
    a.Set(edges=inboard_edges, name=SET_INBOARD)

    # Material.
    create_material(m, BASELINE_HASHIN)

    # Composite layup at baseline ply thickness.
    create_layup(p, BASELINE_PLY_T)

    # Mesh: seed 0.025 m, structured QUAD (default S4R element library).
    faces = p.faces.getSequenceFromMask(mask=('[#1 ]', ), )
    p.seedPart(size=SEED_SIZE, deviationFactor=0.1, minSizeFactor=0.1)
    p.setMeshControls(regions=faces, elemShape=QUAD,
                      technique=STRUCTURED)
    p.generateMesh()

    # Locate the centre reference node ONCE (mesh is static across runs).
    global REF_NODE_LABEL
    best = None
    for n in p.nodes:
        c = n.coordinates
        d2 = ((c[0] - REF_COORD[0]) ** 2 +
              (c[1] - REF_COORD[1]) ** 2 +
              (c[2] - REF_COORD[2]) ** 2)
        if best is None or d2 < best[0]:
            best = (d2, n.label, c)
    REF_NODE_LABEL = best[1]
    log('Centre reference node: label=%d at %s (target %s)'
        % (best[1], best[2], REF_COORD))

    # Propagate the meshed part to the dependent instance.
    a.regenerate()

    # Step.
    m.StaticStep(name=STEP_NAME, previous='Initial',
                 maxNumInc=MAX_NUM_INC,
                 stabilizationMagnitude=STABILIZATION_MAG,
                 stabilizationMethod=DISSIPATED_ENERGY_FRACTION,
                 continueDampingFactors=False,
                 adaptiveDampingRatio=ADAPTIVE_DAMPING_RATIO,
                 initialInc=INITIAL_INC, minInc=MIN_INC,
                 maxInc=MAX_INC, nlgeom=ON)

    # NOTE: NO SmoothStepAmplitude is created here. The Pressure load
    # below uses amplitude=UNSET, which makes Abaqus use the static
    # step's default linear ramp (0 -> 1 over the step). The macro's
    # smooth ramp caused the floor model to misbehave.

    # BC: encastre on inboard edges, in Initial step (propagates).
    m.EncastreBC(name=BC_NAME, createStepName='Initial',
                 region=a.sets[SET_INBOARD], localCsys=None)

    # Load: uniform pressure on top surface, default linear ramp.
    # Baseline magnitude is just a placeholder; apply_parameters
    # overrides it per row.
    baseline_pa = LOAD_SIGN * 6000.0   # -6000 Pa placeholder
    m.Pressure(name=LOAD_NAME, createStepName=STEP_NAME,
               region=a.surfaces[SURF_NAME], distributionType=UNIFORM,
               field='', magnitude=baseline_pa, amplitude=UNSET)

    # Field output: only the last increment of U + 4 Hashin criteria.
    m.fieldOutputRequests['F-Output-1'].setValues(
        variables=('U', 'HSNFTCRT', 'HSNFCCRT', 'HSNMTCRT', 'HSNMCCRT'),
        frequency=LAST_INCREMENT)

    # History output: delete (LHS efficiency).
    if 'H-Output-1' in m.historyOutputRequests.keys():
        del m.historyOutputRequests['H-Output-1']


# ----------------------------------------------------------------------
# Per-row parameter override -- no remeshing.
# ----------------------------------------------------------------------
def apply_parameters(load_Pa, total_thickness_m, strength_mult):
    """Override load, ply thickness, and Hashin strengths for one run.
    Load magnitude is mutable -> setValues.
    Thickness + Hashin: del+recreate the layup and the material
    (CompositePly and material behaviour objects have no setValues)."""
    m = mdb.models[MODEL_NAME]
    p = m.parts[PART_NAME]

    # Pressure: positive CSV magnitude, applied negative for downforce.
    pressure_pa = LOAD_SIGN * load_Pa
    m.loads[LOAD_NAME].setValues(magnitude=pressure_pa)

    # Thickness + Hashin: recreate.
    ply_t = total_thickness_m / N_PLIES
    scaled_hashin = tuple(v * strength_mult for v in BASELINE_HASHIN)

    del p.compositeLayups[LAYUP_NAME]
    del m.materials[MAT_NAME]
    create_material(m, scaled_hashin)
    create_layup(p, ply_t)

    m.rootAssembly.regenerate()


# ----------------------------------------------------------------------
# Solver execution
# ----------------------------------------------------------------------
def run_job(run_id):
    job_name = 'Job_Floor_%d' % run_id
    cleanup(run_id)

    # Serial: numCpus=1, no multiprocessingMode.
    j = mdb.Job(name=job_name, model=MODEL_NAME, type=ANALYSIS,
                memory=90, memoryUnits=PERCENTAGE,
                getMemoryFromAnalysis=True, explicitPrecision=SINGLE,
                nodalOutputPrecision=SINGLE, resultsFormat=ODB,
                numCpus=1, numGPUs=0)
    j.submit()
    j.waitForCompletion()

    # job.status is unreliable under noGUI -- confirm from the .sta file.
    job_status = mdb.jobs[job_name].status
    sta_path   = job_name + '.sta'
    odb_path   = job_name + '.odb'

    sta_ok = False
    if os.path.exists(sta_path):
        f = open(sta_path)
        try:
            sta_ok = ('COMPLETED SUCCESSFULLY' in f.read())
        finally:
            f.close()

    if not (sta_ok or job_status == COMPLETED):
        raise RuntimeError(
            'Job %s did not complete (status=%s, sta_ok=%s) -- '
            'inspect %s.msg and %s.dat'
            % (job_name, job_status, sta_ok, job_name, job_name))
    if not os.path.exists(odb_path):
        raise RuntimeError('Job %s produced no ODB' % job_name)
    return odb_path


# ----------------------------------------------------------------------
# Final-frame envelope extraction
# ----------------------------------------------------------------------
def _fmt_xyz(c):
    if c is None:
        return '(?,?,?)'
    return '(%.4f, %.4f, %.4f)' % (c[0], c[1], c[2])


def element_centroid(odb, element_label):
    for inst in odb.rootAssembly.instances.values():
        try:
            elem = inst.getElementFromLabel(element_label)
            coords = [inst.getNodeFromLabel(nl).coordinates
                      for nl in elem.connectivity]
            n = len(coords)
            return (sum(c[0] for c in coords) / n,
                    sum(c[1] for c in coords) / n,
                    sum(c[2] for c in coords) / n)
        except Exception:
            continue
    return None


def extract_envelope(odb_path):
    odb = openOdb(path=odb_path, readOnly=True)
    try:
        frames = odb.steps[STEP_NAME].frames
        if len(frames) == 0:
            raise RuntimeError('No frames in step %s' % STEP_NAME)
        fo = frames[len(frames) - 1].fieldOutputs

        centroid_cache = {}
        def get_centroid(elabel):
            if elabel not in centroid_cache:
                centroid_cache[elabel] = element_centroid(odb, elabel)
            return centroid_cache[elabel]

        def in_root_zone(centroid):
            if centroid is None or ROOT_EXCLUSION_M <= 0.0:
                return False
            return abs(centroid[ROOT_AXIS] - ROOT_COORD) < ROOT_EXCLUSION_M

        result = {}
        locations = []
        for key in HASHIN_KEYS:
            if key not in fo.keys():
                raise RuntimeError('Field %s missing from ODB' % key)
            best = None
            for v in fo[key].values:
                cen = get_centroid(v.elementLabel)
                if in_root_zone(cen):
                    continue
                if best is None or v.data > best[0]:
                    best = (v.data, v, cen)
            if best is None:
                raise RuntimeError(
                    'Field %s has no values outside the exclusion zone'
                    % key)
            result[key] = best[0]
            fv = best[1]
            sp = fv.sectionPoint.number if fv.sectionPoint else None
            locations.append(
                '%s = %.5g  @ elem %s, IP %s, SP %s, centroid %s'
                % (key, best[0], fv.elementLabel, fv.integrationPoint,
                   sp, _fmt_xyz(best[2])))

        if 'U' not in fo.keys():
            raise RuntimeError('Field U missing from ODB')
        u3 = fo['U'].getScalarField(componentLabel='U3')

        best_u       = None
        u3_at_centre = None
        for v in u3.values:
            if best_u is None or abs(v.data) > abs(best_u[0]):
                best_u = (v.data, v)
            if v.nodeLabel == REF_NODE_LABEL:
                u3_at_centre = v.data
        if best_u is None:
            raise RuntimeError('Field U3 has no values')
        result['U3']        = abs(best_u[0])
        result['U3_centre'] = u3_at_centre
        uv = best_u[1]
        try:
            ucoord = uv.instance.getNodeFromLabel(uv.nodeLabel).coordinates
        except Exception:
            ucoord = None
        locations.append(
            'U3 = %.5g (signed %.5g)  @ node %s, coords %s'
            % (abs(best_u[0]), best_u[0], uv.nodeLabel,
               _fmt_xyz(ucoord)))
        locations.append('U3_centre = %s  @ centre ref node %s'
                          % (u3_at_centre, REF_NODE_LABEL))

        result['_locations'] = locations
        return result
    finally:
        odb.close()


# ----------------------------------------------------------------------
# Hard-drive protection
# ----------------------------------------------------------------------
def cleanup(run_id):
    prefix = 'Job_Floor_%d.' % run_id
    for fname in os.listdir('.'):
        if fname.startswith(prefix):
            try:
                os.remove(fname)
            except OSError:
                pass


# ----------------------------------------------------------------------
# Resume support
# ----------------------------------------------------------------------
def load_completed_ids(path):
    done = set()
    if os.path.exists(path):
        f = open_csv(path, 'r')
        try:
            for row in csv.DictReader(f):
                try:
                    done.add(int(row['run_id']))
                except (KeyError, ValueError):
                    pass
        finally:
            f.close()
    return done


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    if len(sys.argv) > 1 and sys.argv[-1].lower().endswith('.csv'):
        batch_file = sys.argv[-1]
    else:
        batch_file = 'floor_smoke.csv'

    results_file = derive_results_filename(batch_file)

    open(DEBUG_LOG, 'w').close()
    log('=== floor batch start: %s -> %s ===' % (batch_file, results_file))

    if not os.path.exists(batch_file):
        log('ERROR: batch file not found: %s' % batch_file)
        print('ERROR: batch file not found: %s' % batch_file)
        return

    print('Building base floor model (once)...')
    log('Building base floor model (once)...')
    try:
        build_model()
        log('Build OK')
    except Exception:
        log('BUILD FAILED:')
        log(traceback.format_exc())
        print('Build failed -- see floor_debug.log')
        return

    done   = load_completed_ids(results_file)
    is_new = not os.path.exists(results_file)
    try:
        out = open_csv(results_file, 'a')
    except (IOError, OSError):
        msg = ('ERROR: cannot open %s -- it is most likely open in '
               'Excel. Close it and re-run.' % results_file)
        log(msg)
        print(msg)
        return
    writer = csv.DictWriter(out, fieldnames=OUTPUT_COLUMNS)
    if is_new:
        writer.writeheader()
        out.flush()

    f = open_csv(batch_file, 'r')
    rows = list(csv.DictReader(f))
    f.close()
    log('Processing %d rows from %s' % (len(rows), batch_file))
    print('Processing %d rows from %s' % (len(rows), batch_file))

    for row in rows:
        run_id   = int(row[COL_RUN_ID])
        batch_id = row.get(COL_BATCH_ID, '')
        if run_id in done:
            log('run %d already in results -- skipping' % run_id)
            continue

        load_Pa = float(row[COL_LOAD])
        total_t = float(row[COL_THICKNESS])
        mult    = float(row[COL_STRENGTH])

        record = {'run_id': run_id, 'batch_id': batch_id,
                  COL_LOAD: row[COL_LOAD],
                  COL_THICKNESS: row[COL_THICKNESS],
                  COL_STRENGTH: row[COL_STRENGTH]}
        log('--- run %d: load=%s Pa (applied=%s Pa), thickness=%s, mult=%s'
            % (run_id, load_Pa, LOAD_SIGN * load_Pa, total_t, mult))
        try:
            log('run %d: applying parameters...' % run_id)
            apply_parameters(load_Pa, total_t, mult)
            log('run %d: submitting job...' % run_id)
            env  = extract_envelope(run_job(run_id))
            locs = env.pop('_locations', [])
            record['HSNFTCRT']  = env['HSNFTCRT']
            record['HSNFCCRT']  = env['HSNFCCRT']
            record['HSNMTCRT']  = env['HSNMTCRT']
            record['HSNMCCRT']  = env['HSNMCCRT']
            record['U3_max']    = env['U3']
            record['U3_centre'] = env.get('U3_centre')
            record['status']    = 'COMPLETED'
            log('run %d: COMPLETED  %s' % (run_id, env))
            for line in locs:
                log('    ' + line)
            print('  run %d OK' % run_id)
            cleanup(run_id)
        except Exception:
            err = sys.exc_info()[1]
            for k in ('HSNFTCRT', 'HSNFCCRT', 'HSNMTCRT',
                      'HSNMCCRT', 'U3_max', 'U3_centre'):
                record[k] = 'FAILED'
            record['status'] = 'FAILED'
            log('run %d FAILED: %s' % (run_id, err))
            log(traceback.format_exc())
            print('  run %d FAILED: %s' % (run_id, err))
            # Scratch files (.dat/.msg) are kept on failure.
        finally:
            writer.writerow(record)
            out.flush()

    out.close()
    log('=== floor batch complete: %s -> %s ===' % (batch_file, results_file))
    print('Batch complete: %s  (results -> %s)' % (batch_file, results_file))


if __name__ == '__main__':
    main()
