"""운영 전망용 기후값 파일 models/clim_init{mm}.nc 만들기 (재예보 검증 없이).

  CDS_DIR=... python seas5_monthly/make_clim.py --init 12 [--from models/clim_init10.nc]

ERA5 기후값(1991~2020, 1993~2016)은 달별 평균이라 초기화 달과 무관하므로 이미 있는 clim 파일에서 가져오고,
해당 초기화 달의 SEAS5 재예보(1993~2016)만 받아 재예보 기후값(hc)을 새로 계산한다.
필요한 자료: CDS_DIR/seas5_hind_{mm}_*.nc  (get_cds.py --only seas5 --no-fc --init mm)
리드별 ACC·RPSS 등 재예보 검증 산출물은 만들지 않는다 → 필요하면 hindcast_verify.py --init mm (ERA5 원자료 필요).
"""
import argparse, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "pyesd"))
import predictors as pr, apply as ap  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="초기화 달(쉼표 구분 가능, 예: 12,1)")
    p.add_argument("--from", dest="src", default=None, help="ERA5 기후값을 가져올 clim 파일 (기본: models/clim_init*.nc 중 첫 파일)")
    p.add_argument("--cds", default=os.environ.get("CDS_DIR", "data/cds"))
    a = p.parse_args()
    src = Path(a.src) if a.src else sorted(ap.MODELS.glob("clim_init*.nc"))[0]
    c9120, c9316, hc_ref = pr.load_clims(src)
    print(f"ERA5 기후값: {src.name} ({len(c9120)}개 장)", flush=True)
    for mm in [int(m) for m in a.init.split(",")]:
        hc = pr.hind_clim(pr.load_seas5(a.cds, "hind", mm))
        miss = [k for k in hc_ref if k not in hc]
        if miss:
            sys.exit(f"init {mm:02d}: 재예보에 없는 장 {miss} — {src.name}와 같은 장을 모두 받아야 합니다")
        for k in hc_ref:
            if hc[k].shape != hc_ref[k].shape:
                sys.exit(f"init {mm:02d}: {k} 격자 {hc[k].shape} ≠ 기준 {hc_ref[k].shape}")
        out = ap.MODELS / f"clim_init{mm:02d}.nc"
        pr.save_clims(out, c9120, c9316, hc)
        chk = pr.load_clims(out)[2]
        assert set(chk) == set(hc_ref), (set(chk) ^ set(hc_ref))
        print(f"저장 models/{out.name} {out.stat().st_size // 1024} KB, 재예보 기후 {len(chk)}개 장", flush=True)


if __name__ == "__main__":
    main()
