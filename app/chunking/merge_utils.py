def merge_empty_parent_chunks(chunks: list) -> list:
    """
    Merge empty parent section chunks with their child chunks.
    Prevents embedding empty headings while preserving hierarchy.
    """

    merged = []
    i = 0

    while i < len(chunks):
        chunk = chunks[i]

        # ❗ Never merge document title (level 0)
        if chunk.get("section_level") == 0:
            merged.append(chunk)
            i += 1
            continue

        # If chunk has no content, try to absorb child chunks
        if not chunk.get("content"):
            j = i + 1

            while (
                j < len(chunks)
                and chunks[j].get("section_level") is not None
                and chunks[j]["section_level"] > chunk["section_level"]
            ):
                chunk["content"].extend(chunks[j].get("content", []))
                j += 1

            merged.append(chunk)
            i = j
        else:
            merged.append(chunk)
            i += 1

    return merged
