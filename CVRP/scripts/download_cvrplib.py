from __future__ import annotations

import argparse
from dataclasses import dataclass
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CVRPLIB_REPOSITORY = "https://github.com/vidalt/CVRPLIB.git"
OFFICIAL_CVRPLIB_INSTANCES = (
    "https://galgos.inf.puc-rio.br/cvrplib/index.php/en/cvrp/instances"
)
OFFICIAL_CVRPLIB_BASE = "https://galgos.inf.puc-rio.br"
CVRP_FAMILIES = (
    "A",
    "B",
    "DIMACS",
    "E",
    "F",
    "Golden",
    "Li",
    "M",
    "P",
    "Taillard",
    "X",
    "XL",
    "XML",
)


@dataclass(frozen=True)
class _DownloadRecord:
    relative_path: Path
    source_path: Path | None = None
    instance_url: str | None = None
    solution_url: str | None = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Descarga instancias y soluciones de referencia CVRP desde "
            "el repositorio de CVRPLIB."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "cvrplib",
        help="directorio destino (por defecto: data/cvrplib)",
    )
    parser.add_argument(
        "--families",
        default=",".join(CVRP_FAMILIES),
        help=f"familias separadas por coma; disponibles: {', '.join(CVRP_FAMILIES)}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="descarga solo las primeras N instancias seleccionadas (para prueba rápida)",
    )
    parser.add_argument(
        "--limit-per-family",
        type=int,
        help="descarga como máximo N instancias por familia",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="reemplaza archivos existentes en el directorio destino",
    )
    return parser


def run_git(arguments: list[str], repository_path: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repository_path if repository_path.exists() else None,
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("Git no está instalado o no está disponible en PATH") from error
    except subprocess.CalledProcessError as error:
        details = error.stderr.strip() or error.stdout.strip()
        raise RuntimeError(f"falló git {' '.join(arguments)}: {details}") from error
    return completed.stdout.strip()


def _official_xl_records(html: str) -> list[_DownloadRecord]:
    records: list[_DownloadRecord] = []
    rows = re.findall(r"<tr\b[^>]*>.*?</tr>", html, flags=re.IGNORECASE | re.DOTALL)
    for row in rows:
        instance_match = re.search(
            r'<a[^>]+href="([^"]*/download/instance/(\d+))"[^>]*>\s*(XL[^<\s]+)\s*</a>',
            row,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if instance_match is None:
            continue

        instance_href, instance_id, name = instance_match.groups()
        solution_match = re.search(
            r'href="([^"]*/download/bks/\d+)"',
            row,
            flags=re.IGNORECASE,
        )
        solution_url = (
            urljoin(OFFICIAL_CVRPLIB_BASE, solution_match.group(1))
            if solution_match is not None
            else None
        )
        records.append(
            _DownloadRecord(
                relative_path=Path("XL") / "Instances" / f"{name}.vrp",
                instance_url=urljoin(
                    OFFICIAL_CVRPLIB_BASE,
                    instance_href or f"/cvrplib/index.php/en/download/instance/{instance_id}",
                ),
                solution_url=solution_url,
            )
        )

    return records


def _download_file(url: str, destination: Path) -> None:
    try:
        with urlopen(url, timeout=60) as response:
            content = response.read()
    except OSError as error:
        raise RuntimeError(f"falló la descarga desde CVRPLib ({url}): {error}") from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)


def download_suite(
    output_directory: Path,
    families: tuple[str, ...],
    limit: int | None,
    limit_per_family: int | None,
    force: bool,
) -> tuple[int, int, str]:
    output_directory.mkdir(parents=True, exist_ok=True)
    records: list[_DownloadRecord] = []
    revision_parts: list[str] = []
    repository_path: Path | None = None
    temporary_directory = tempfile.TemporaryDirectory(prefix="cvrplib-source-")
    try:
        github_families = tuple(family for family in families if family != "XL")
        if github_families:
            repository_path = Path(temporary_directory.name) / "source"
            run_git(
                [
                    "clone",
                    "--depth",
                    "1",
                    "--filter=blob:none",
                    "--sparse",
                    CVRPLIB_REPOSITORY,
                    str(repository_path),
                ],
                repository_path,
            )
            sparse_paths = [
                item
                for family in github_families
                for item in (f"{family}/Instances", f"{family}/Solutions")
            ]
            run_git(["sparse-checkout", "set", *sparse_paths], repository_path)
            run_git(["checkout"], repository_path)
            revision_parts.append(f"GitHub CVRPLIB@{run_git(['rev-parse', 'HEAD'], repository_path)}")

            for family in github_families:
                family_instances = sorted(
                    (repository_path / family / "Instances").rglob("*.vrp")
                )
                if not family_instances:
                    raise ValueError(f"no se encontraron instancias en la familia {family}")
                if limit_per_family is not None:
                    family_instances = family_instances[:limit_per_family]
                records.extend(
                    _DownloadRecord(
                        relative_path=instance_path.relative_to(repository_path),
                        source_path=instance_path,
                    )
                    for instance_path in family_instances
                )

        if "XL" in families:
            try:
                with urlopen(OFFICIAL_CVRPLIB_INSTANCES, timeout=60) as response:
                    html = response.read().decode("utf-8")
            except (OSError, UnicodeDecodeError) as error:
                raise RuntimeError(f"no se pudo consultar la lista oficial CVRPLib: {error}") from error
            xl_records = _official_xl_records(html)
            if not xl_records:
                raise ValueError("no se encontraron instancias XL en la lista oficial CVRPLib")
            if limit_per_family is not None:
                xl_records = xl_records[:limit_per_family]
            records.extend(xl_records)
            revision_parts.append("Official CVRPLib XL")

        records.sort(key=lambda record: record.relative_path.as_posix())
        if limit is not None:
            records = records[:limit]

        downloaded = 0
        skipped = 0
        for record in records:
            if record.source_path is not None:
                family = record.relative_path.parts[0]
                companion_solution = (
                    repository_path
                    / family
                    / "Solutions"
                    / f"{record.source_path.stem}.sol"
                )
                files = [(record.source_path, record.relative_path)]
                if companion_solution.is_file():
                    files.append(
                        (
                            companion_solution,
                            Path(family) / "Solutions" / companion_solution.name,
                        )
                    )
                for source_path, relative_path in files:
                    destination = output_directory / relative_path
                    if destination.exists() and not force:
                        skipped += 1
                        continue
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_path, destination)
                    downloaded += 1
            else:
                if record.instance_url is None:
                    raise ValueError(f"no hay URL de descarga para {record.relative_path}")
                official_files = [
                    (record.instance_url, record.relative_path),
                ]
                if record.solution_url is not None:
                    official_files.append(
                        (
                            record.solution_url,
                            Path("XL")
                            / "Solutions"
                            / f"{record.relative_path.stem}.sol",
                        )
                    )
                for url, relative_path in official_files:
                    destination = output_directory / relative_path
                    if destination.exists() and not force:
                        skipped += 1
                        continue
                    _download_file(url, destination)
                    downloaded += 1

        revision = "; ".join(revision_parts)
        revision_file = output_directory / ".cvrplib-source-revision"
        if force or not revision_file.exists():
            revision_file.write_text(revision + "\n", encoding="utf-8")
        elif "Official CVRPLib XL" in revision and "Official CVRPLib XL" not in revision_file.read_text(encoding="utf-8"):
            previous_revision = revision_file.read_text(encoding="utf-8").strip()
            revision_file.write_text(
                f"{previous_revision}; Official CVRPLib XL\n",
                encoding="utf-8",
            )
    finally:
        temporary_directory.cleanup()

    return downloaded, skipped, revision


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit debe ser mayor que cero")
    if args.limit_per_family is not None and args.limit_per_family < 1:
        parser.error("--limit-per-family debe ser mayor que cero")

    selected_families = tuple(
        family.strip() for family in args.families.split(",") if family.strip()
    )
    unknown_families = sorted(set(selected_families) - set(CVRP_FAMILIES))
    if not selected_families or unknown_families:
        parser.error(
            f"familias no válidas: {unknown_families or 'lista vacía'}; "
            f"disponibles: {', '.join(CVRP_FAMILIES)}"
        )

    try:
        downloaded, skipped, revision = download_suite(
            args.output,
            selected_families,
            args.limit,
            args.limit_per_family,
            args.force,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"Fuente: {CVRPLIB_REPOSITORY} @ {revision}")
    print(f"Familias incluidas: {', '.join(selected_families)}")
    print(f"Archivos descargados: {downloaded}")
    print(f"Archivos existentes conservados: {skipped}")
    print(f"Directorio del banco: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
