
import gensim.downloader as api

if __package__:
    from . import config
else:
    import config


def main():
    output_path = config.GLOVE_PATH

    # Skip downloading if embeddings already exist
    if output_path.is_file() and output_path.stat().st_size > 0:
        print(f"GloVe embeddings already exist: {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading GloVe 100d embeddings...")

    embeddings = api.load("glove-wiki-gigaword-100")

    embeddings.save_word2vec_format(
        str(output_path),
        binary=False,
        write_header=False
    )

    print(f"Word vectors: {len(embeddings):,}")
    print(f"Embedding dimension: {embeddings.vector_size}")
    print(f"Embeddings saved to: {output_path}")


if __name__ == "__main__":
    main()
