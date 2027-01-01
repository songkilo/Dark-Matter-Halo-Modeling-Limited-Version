"""Build outputs/shapes/published_shear_inventory.{csv,md}: published WL shear DATA per cluster (not masses)."""
import csv, collections
from pathlib import Path
R = Path(__file__).resolve().parents[2]
cov = list(csv.DictReader(open(R/'data/shear_coverage.csv', encoding='utf-8')))
wl = {r['cluster']: r for r in csv.DictReader(open(R/'outputs/shapes/wl_all_summary.csv', encoding='utf-8'))}
U14 = {'Abell 383','A209','MACS J0416.1-2403','MACSJ 1206','MACSJ0647b','MACSJ0717','MACSJ1149'}  # Umetsu+14 Table 3 (20 clusters)
CS82 = {'ACT-CL J0022.2-0036','ACT_CL_J0215.4_0030'}   # |dec|<1.27, approx footprint
CFHTLS = {'HSCJ020517_043920','SpARCS_J0224_0034','XLSS_J022303.0_043622'}  # approx W1 box
URL = {
 'HSC':('https://hsc-release.mtk.nao.ac.jp/doc/index.php/s19a-shape-catalog-pdr3/','10.1093/pasj/psac006'),
 'KiDS':('https://kids.strw.leidenuniv.nl/DR4/lensing.php','10.1051/0004-6361/202038850'),
 'U14':('https://archive.stsci.edu/prepds/clash/ (photometry+photo-z only; shear NOT posted)','10.1088/0004-637X/795/2/163'),
 'CLASH':('https://archive.stsci.edu/missions/hlsp/clash/<cl>/catalogs/subaru/ (photometry+photo-z, no shapes)','10.3847/0004-637X/821/2/116'),
 'CFHTLenS':('https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/en/community/CFHTLens/','10.1111/j.1365-2966.2012.21952.x'),
 'CS82':('CS82 shear cat: access not verified','')}
rows = []
for c in cov:
    n = c['name']; w = wl.get(n, {}); route = w.get('route', '')
    hits = []
    if 'public HSC Y3' in route:
        hits.append(('catalogue','HSC-SSP PDR3 Y3 shapes (Li+22)','R range per wl_final; ~'+(w.get('n_per_arcmin2') or '?')+' src/arcmin2 (ours)','USABLE (already in wl_final; registered CAS/flat files)')+URL['HSC'])
    if n == 'Abell2744':
        hits.append(('catalogue','KiDS-1000 lensfit SOM-gold (Giblin+21)','0.25-3 Mpc; ~'+(w.get('n_per_arcmin2') or '?')+' src/arcmin2','USABLE (already in wl_final, m,c,n(z) calib)')+URL['KiDS'])
    if n in U14:
        hits.append(('profile (figure only)','Subaru Suprime-Cam, Umetsu+14/16 CLASH','0.9-16 arcmin, 10 bins; Table 3 n_g/beta per cluster, g+ only in Fig. 2','NO: no tabulated g+/DeltaSigma found (not in VizieR; ask author)')+URL['U14'])
    if n in U14 or n == 'MACSJ1423.8+2404':
        hits.append(('photometry only','CLASH Subaru photometric+photo-z catalogue (MAST HLSP)','n/a','NO shapes; only usable as photo-z for own KSB+ shapes')+URL['CLASH'])
    if n in CS82:
        hits.append(('catalogue (unverified)','CFHT CS82 (Stripe82 |dec|<1.27)','z>0.8 cluster, shallow','CANDIDATE: footprint approx; access/calibration not verified')+URL['CS82'])
    if n in CFHTLS:
        hits.append(('catalogue (unverified)','CFHTLenS W1 (approx footprint box)','z>1.2/0.8 -> negligible S/N; HSC already covers','REDUNDANT with HSC')+URL['CFHTLenS'])
    if 'LoCuSS' in c['published_shear_profile'] or 'WtG' in c['published_shear_profile'] or 'CCCP' in c['published_shear_profile']:
        hits.append(('masses only (heuristic membership)','LoCuSS Okabe&Smith16 / WtG Applegate14 / CCCP Hoekstra15','n/a','NO: no shear data/profile tables public')+('see paper','10.1093/mnras/stw1539; 10.1093/mnras/stt2129; 10.1093/mnras/stv275'))
    if n in ('A209','Abell 383','Abell 370','MACS J0416.1-2403') or c['des_frac']=='1.0':
        if 'public HSC' not in route:
            hits.append(('catalogue (infeasible size)','DES Y3 metacal','n/a','NO: 382 GB, server 0.2 MB/s (see des_kids_shear_README)','https://desdr-server.ncsa.illinois.edu/despublic/y3a2_files/y3kp_cats/','10.1093/mnras/stab918'))
    usable = any(h[3].startswith('USABLE') for h in hits)
    src = '+'.join(sorted({'HSC' if 'HSC' in h[1] else 'KiDS' for h in hits if h[3].startswith('USABLE')})) or 'none'
    if not hits: hits=[('none','-','-','-','-','-')]
    for h in hits:
        rows.append(dict(cluster=n,z=c['z'],data_type=h[0],instrument=h[1],coverage_note=h[2],usable_in_pipeline=h[3],url=h[4],doi=h[5],cluster_has_usable=usable,usable_source=src))
out = R/'outputs/shapes/published_shear_inventory.csv'
with open(out,'w',newline='',encoding='utf-8') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
cl = {r['cluster']:(r['cluster_has_usable'],r['usable_source']) for r in rows}
cnt = collections.Counter(s for u,s in cl.values() if u)
nu = sum(1 for u,_ in cl.values() if u)
md = [f"# Published WL shear data inventory ({len(cl)} clusters)\n",
 f"Usable published per-galaxy shear (calibrated catalogue): **{nu}/{len(cl)}** clusters: "+', '.join(f'{k} {v}' for k,v in cnt.items())+".",
 "No tabulated published g_t / DeltaSigma profile with errors found for any cluster: Umetsu+14/16 CLASH (7 of ours) show profiles only in figures; Subaru shear cats not on MAST (only photometry+photo-z); not in VizieR (CDS J/ApJ/795/163 absent). LoCuSS/WtG/CCCP publish masses only.",
 "No single homogeneous source covers most of the sample: Subaru HSC Y3 = 11 clusters (mostly z>0.8 HSC-selected), KiDS = 1. CLASH+LoCuSS+WtG (Subaru) would reach ~25 clusters but data are not public. No *_gt_pub.json written: the usable catalogues are already processed by wl_final.py (*_gt_final.json).",
 "Unverified candidates: CS82 for ACT-CL J0022/J0215 (z>0.8); CFHTLenS W1 redundant with HSC. DES Y3 infeasible (382 GB); DES Y1 shapes (Data Lab) cover the SPT region only, none of our clusters (approx).",
 "Footprint boxes for CS82/CFHTLenS are approximate (recalled, not checked against files).\n",
 "| cluster | z | type | instrument | usable | DOI |","|---|---|---|---|---|---|"]
for r in rows: md.append(f"| {r['cluster']} | {r['z']} | {r['data_type']} | {r['instrument']} | {r['usable_in_pipeline']} | {r['doi']} |")
(R/'outputs/shapes/published_shear_inventory.md').write_text('\n'.join(md),encoding='utf-8')
print(nu, dict(cnt), len(rows))
