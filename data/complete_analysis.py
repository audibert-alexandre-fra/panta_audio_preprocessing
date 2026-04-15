import sqlite3
from pathlib import Path


def analyze_db(db_path: Path) -> dict | None:
    """Analyse une base de données et retourne les statistiques."""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Vérifier que la table segments existe
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='segments'")
        if not cursor.fetchone():
            conn.close()
            return None

        # Moyenne des scores de transcription
        cursor.execute("SELECT AVG(score_transcription) FROM segments")
        avg_score = cursor.fetchone()[0]

        # Nombre total d'heures (start_time en secondes → heures)
        cursor.execute("SELECT SUM(duration) FROM segments")
        total_seconds = cursor.fetchone()[0] or 0
        total_hours = total_seconds / 3600

        # Nombre d'heures après filtrage (music_detection=False ET score < 0.1)
        cursor.execute("""
            SELECT SUM(duration) FROM segments
            WHERE music_detection = 0
            AND score_transcription < 0.1
        """)
        filtered_seconds = cursor.fetchone()[0] or 0
        filtered_hours = filtered_seconds / 3600

        # Nombre de segments total et filtré
        cursor.execute("SELECT COUNT(*) FROM segments")
        total_segments = cursor.fetchone()[0]

        cursor.execute("""
            SELECT COUNT(*) FROM segments
            WHERE music_detection = 0
            AND score_transcription < 0.1
        """)
        filtered_segments = cursor.fetchone()[0]

        conn.close()

        return {
            "avg_score": avg_score,
            "total_hours": total_hours,
            "filtered_hours": filtered_hours,
            "total_segments": total_segments,
            "filtered_segments": filtered_segments,
        }

    except Exception as e:
        print(f"  [ERREUR] Impossible de lire {db_path}: {e}")
        return None


def find_and_analyze(root_dir: str = ".") -> None:
    """Parcourt récursivement les dossiers et analyse tous les .db trouvés."""
    root = Path(root_dir)
    db_files = sorted(root.rglob("*.db"))

    if not db_files:
        print(f"Aucun fichier .db trouvé dans '{root_dir}'.")
        return

    output_lines = []
    output_lines.append("=" * 70)
    output_lines.append("RAPPORT D'ANALYSE DES BASES DE DONNÉES")
    output_lines.append(f"Dossier racine : {root.resolve()}")
    output_lines.append(f"Nombre de fichiers .db trouvés : {len(db_files)}")
    output_lines.append("=" * 70)
    output_lines.append("")

    global_total_hours = 0
    global_filtered_hours = 0
    valid_db_count = 0

    for db_path in db_files:
        print(f"Analyse de : {db_path}")
        stats = analyze_db(db_path)

        output_lines.append(f"Base de données : {db_path}")
        output_lines.append("-" * 50)

        if stats is None:
            output_lines.append("  ⚠️  Table 'segments' absente ou erreur de lecture.")
        else:
            avg = stats["avg_score"]
            avg_str = f"{avg:.6f}" if avg is not None else "N/A"

            output_lines.append(f"  Segments total         : {stats['total_segments']}")
            output_lines.append(f"  Segments filtrés       : {stats['filtered_segments']}")
            output_lines.append(f"  Score moyen            : {avg_str}")
            output_lines.append(f"  Durée totale           : {stats['total_hours']:.4f} h  ({stats['total_hours'] * 3600:.1f} s)")
            output_lines.append(f"  Durée après filtrage   : {stats['filtered_hours']:.4f} h  ({stats['filtered_hours'] * 3600:.1f} s)")

            global_total_hours += stats["total_hours"]
            global_filtered_hours += stats["filtered_hours"]
            valid_db_count += 1

        output_lines.append("")

    # Résumé global
    output_lines.append("=" * 70)
    output_lines.append("RÉSUMÉ GLOBAL")
    output_lines.append("=" * 70)
    output_lines.append(f"  Bases analysées avec succès : {valid_db_count} / {len(db_files)}")
    output_lines.append(f"  Durée totale cumulée        : {global_total_hours:.4f} h")
    output_lines.append(f"  Durée filtrée cumulée       : {global_filtered_hours:.4f} h")
    output_lines.append("")

    # Sauvegarde dans un fichier texte
    output_path = Path("rapport_bases.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(output_lines))

    print(f"\n✅ Rapport sauvegardé dans : {output_path.resolve()}")
    print("\n".join(output_lines[-8:]))  # Affiche le résumé dans le terminal


if __name__ == "__main__":
    import sys
    # Passer un dossier en argument ou utiliser le dossier courant
    root_dir =   "/lustre/fsstor/projects/rech/oou/commun/data_model_generatif/aligned/"
    find_and_analyze(root_dir)
