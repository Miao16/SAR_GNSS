import argparse
import os


def main():
    parser = argparse.ArgumentParser(description="无人机 SAR 航迹插值与聚焦")
    parser.add_argument("--real", action="store_true", help="使用实测回波，首次下载约 711 MB")
    args = parser.parse_args()

    # 在 NumPy 加载前限制线程，避免小矩阵反复并行调度。
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    from src import plots
    from src.autofocus import measured_aperture
    from src.experiment import compare

    plots.setup()
    if args.real:
        plots.measured(measured_aperture())
    else:
        images, residuals, profiles, hits = compare()
        plots.focus(images, residuals)
        plots.resolution(profiles, hits)


if __name__ == "__main__":
    main()
