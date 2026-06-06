import os
import re
import json
import hashlib
import numpy as np
from pymilvus import MilvusClient, DataType
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser.text.sentence import CHUNKING_REGEX
from llama_index.core.node_parser.text.utils import split_by_regex, split_by_sentence_tokenizer
from lib.tool import TextEmbedder
from lib.milvus_grpc_options import MILVUS_LITE_GRPC_OPTIONS

# --- Constants ---
# BGE-M3 supports up to 8192 tokens. To be safe, we work at character level with a conservative upper bound.
MAX_CHUNK_CHARS = 8000 
OVERLAP_RATIO = 0.15  # Sliding window overlap ratio: 15%

@dataclass
class ContextTextParagraphEmbeddingData:
    source_file: str
    chunk_index: int
    content_type: str   # Either 'h2_with_h1_context' or 'h1_standalone'
    h1_title: str
    h2_title: str
    h1_content: str     
    h2_content: str     
    content: str
    hash: str



class ContextText2Vec:
    def __init__(self, 
                model_path: str,
                input_dir: str, 
                db_path: str = "VectorDatabase",
                batch_size: int = 64,
                collection_name: str = "ContextText2Vec",
                save_json_backup: bool = True):
        
        self.batch_size = batch_size        
        self.input_dir = input_dir
        self.save_json_backup = save_json_backup
        self.db_path = os.path.join(db_path, "ContextText2Vec.db")
        self.collection_name = collection_name

        # Same SentenceSplitter settings as MRAG/MRAGIndexer (256-token units before merge).
        self._sentence_splitter = SentenceSplitter(chunk_size=256, chunk_overlap=0)
        
        # Initialize TextEmbedder
        self.embedding_model = TextEmbedder(model_path)

    def get_md_files(self) -> List[str]:
        md_files = []   
        if not os.path.exists(self.input_dir):
            return []
        
        for filename in os.listdir(self.input_dir):
            if filename.endswith('.md'):
                md_files.append(filename)

        if not md_files:
            return []

        # Sort markdown files in a stable numeric order, e.g. arxiv_0, arxiv_1, ...
        def _sort_key(name: str):
            base = os.path.splitext(name)[0]
            m = re.search(r"(\d+)", base)
            idx = int(m.group(1)) if m else -1
            prefix = re.sub(r"\d+", "", base)
            return (prefix, idx, name)

        return sorted(md_files, key=_sort_key)

    def extract_chunks_from_markdown(self, file_path: str, filename: str) -> List[ContextTextParagraphEmbeddingData]:
        """
        Core splitting logic:
        1. Parse the document structure (H1 -> [H1_Intro, children H2s]).
        2. Based on this structure, generate flat chunks (with sliding-window processing for long content).
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                # Remove inline image links to avoid noise in pure text encoding
                content_cleaned = re.sub(r'!\[.*?\]\(.*?\)', '', content)
                if not content_cleaned:
                    return []
        except Exception:
            return []

        lines = content_cleaned.split('\n')
        all_embedding_chunks: List[ContextTextParagraphEmbeddingData] = []
        chunk_index = 0

        # --- Phase 1: structural parsing ---
        # Target structure: a list of H1 sections, each with optional intro and H2 children
        parsed_sections = []
        
        current_h1_section = None
        current_h2_section = None
        buffer = [] 

        def flush_h2():
            """Flush the current H2 buffer into the current H1 section."""
            nonlocal current_h2_section, buffer
            if current_h1_section and current_h2_section:
                current_h2_section["h2_content"] = "\n".join(buffer).strip()
                current_h1_section["h2_children"].append(current_h2_section)
                buffer = []
                current_h2_section = None

        def flush_h1_intro():
            """Flush H1 intro content (lines between H1 and the first H2 of this H1)."""
            nonlocal current_h1_section, buffer
            if current_h1_section and not current_h1_section["h2_children"]:
                current_h1_section["h1_intro"] = "\n".join(buffer).strip()
            buffer = []

        for line in lines:
            line_stripped = line.strip()
            
            # Detect H1
            h1_match = re.match(r'^#\s+(.+)', line_stripped)
            if h1_match:
                # Finalize previous state before starting a new H1
                flush_h2() 
                if current_h1_section and buffer:
                     # Handle any remaining text at the end of the previous H1
                     if not current_h1_section["h2_children"]:
                         current_h1_section["h1_intro"] = "\n".join(buffer).strip()
                
                buffer = []  # clear buffer
                
                # Create a new H1 section
                current_h1_section = {
                    "h1_title": h1_match.group(1).strip(),
                    "h1_intro": "",
                    "h2_children": []
                }
                parsed_sections.append(current_h1_section)
                current_h2_section = None
                continue

            # Detect H2
            h2_match = re.match(r'^##\s+(.+)', line_stripped)
            if h2_match:
                # Finalize previous H2
                flush_h2()
                # If this is the first H2 under the current H1, the previous buffer is H1 intro
                if current_h1_section and not current_h1_section["h2_children"]:
                    flush_h1_intro()
                
                # Create a new H2 section
                current_h2_section = {
                    "h2_title": h2_match.group(1).strip(),
                    "h2_content": ""
                }
                buffer = []
                continue
            
            # Normal body content
            if line_stripped:
                buffer.append(line_stripped)

        # Finalize after the main loop finishes
        flush_h2()
        if current_h1_section and not current_h1_section["h2_children"] and buffer:
            current_h1_section["h1_intro"] = "\n".join(buffer).strip()


        # --- Sentence-level sliding window and context budget ---
        def _build_context_with_budget(h1_title: str, h1_intro: str, h2_title: str, max_chars: int) -> Tuple[str, str]:
            """
            Build context_str = H1_title + H1_intro + H2_title with a hard character budget:
            - Always reserve at least 2000 characters for the main body (content).
            - If H1 intro is too long, truncate H1 intro from the tail.
            - H1 and H2 titles are never truncated.
            Returns:
            - context_str: context string actually used to build the embedding text.
            - trimmed_h1_intro: possibly truncated H1 intro (should be written back to chunk.h1_content).
            """
            h1_title = h1_title or ""
            h2_title = h2_title or ""
            h1_intro = h1_intro or ""

            # Goal: len(context_str) <= max_chars - 2000 so that body still has >= 2000 chars
            max_context_len = max_chars - 2000
            if max_context_len <= 0:
                # Extreme case: if even the titles do not fit, keep only titles and drop H1 intro
                parts_no_intro = []
                if h1_title: parts_no_intro.append(f"# {h1_title}")
                if h2_title: parts_no_intro.append(f"## {h2_title}")
                context_str = "\n".join(parts_no_intro)
                return context_str, ""

            # Length of titles only (H1 + H2)
            # base_parts = [p for p in [h1_title, h2_title] if p]
            # base_len = sum(len(p) for p in base_parts)
            # At most 2 newline characters (H1\nH2 or H1\nintro\nH2) in the worst case
            
            # Calculate base length with markdown symbols
            base_len = 0
            if h1_title: base_len += len(h1_title) + 2 # "# "
            if h2_title: base_len += len(h2_title) + 3 # "## "
            
            max_intro_len = max_context_len - base_len - 2

            if max_intro_len <= 0 or not h1_intro:
                trimmed_intro = ""
            else:
                # Truncate the intro text if necessary (keep the first max_intro_len characters)
                trimmed_intro = h1_intro[:max_intro_len]

            parts = []
            if h1_title: parts.append(f"# {h1_title}")
            if trimmed_intro: parts.append(trimmed_intro)
            if h2_title: parts.append(f"## {h2_title}")
            
            context_str = "\n".join(p for p in parts if p)
            return context_str, trimmed_intro

        # --- Sentence-level sliding window: cut on sentence boundaries with ~15% overlap ---
        def _split_into_sentences(text: str) -> List[str]:
            """
            LlamaIndex SentenceSplitter (same settings as MRAGIndexer): _split(256),
            then Punkt, then CHUNKING_REGEX when the body is still a single unit.
            """
            if not text:
                return []

            sp = self._sentence_splitter
            splits = sp._split(text, chunk_size=sp.chunk_size)
            out = [s.text.strip() for s in splits if s.text.strip()]
            if len(out) > 1:
                return out

            if len(out) == 1:
                t = out[0]
                st = split_by_sentence_tokenizer()(t)
                if len(st) > 1:
                    return [x.strip() for x in st if x.strip()]
                rx_pat = sp.secondary_chunking_regex or CHUNKING_REGEX
                if rx_pat:
                    finer = [x.strip() for x in split_by_regex(rx_pat)(t) if x.strip()]
                    if len(finer) > 1:
                        return finer

            return out

        def split_content_with_window(context_str: str, main_content: str, max_chars: int) -> List[str]:
            """
            If (context + main_content) > max_chars, apply a **sentence-aware** sliding window
            over main_content:
            - Each window is composed of full sentences.
            - Adjacent windows have at least ~15% character overlap (may be slightly more to keep sentences whole).
            """
            full_len = len(context_str) + len(main_content)

            # If total length is within the limit, keep the original body
            if full_len <= max_chars:
                return [main_content]

            # Compute budget for the body content
            available_len = max_chars - len(context_str)

            # Extreme-case guard: if context already consumes almost everything,
            # still reserve a minimum budget for the body (BGE-M3 tolerates slight overflow).
            if available_len < 2000:
                available_len = 2000

            sentences = _split_into_sentences(main_content)
            if not sentences:
                return [main_content]

            # Pre-compute sentence lengths for efficient windowing
            sent_lens = [len(s) for s in sentences]
            n = len(sentences)

            chunks: List[str] = []
            start_idx = 0

            while start_idx < n:
                cur_len = 0
                end_idx = start_idx

                # Fill the window starting from start_idx until we approach available_len
                while end_idx < n:
                    if cur_len + sent_lens[end_idx] <= available_len or cur_len == 0:
                        cur_len += sent_lens[end_idx]
                        end_idx += 1
                    else:
                        break

                # Safety: ensure at least one sentence per window
                if end_idx == start_idx:
                    end_idx = start_idx + 1
                    cur_len = sent_lens[start_idx]

                # Actual body text for this window
                chunk_text = "".join(sentences[start_idx:end_idx]).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                # If we reached the end, exit the loop
                if end_idx >= n:
                    break

                # Target overlap length based on current window length
                target_overlap = int(cur_len * OVERLAP_RATIO)
                if target_overlap <= 0:
                    target_overlap = 1

                # Move new_start backwards so that [new_start, end_idx) has length >= target_overlap
                overlap_len = 0
                new_start = end_idx - 1
                while new_start > start_idx and overlap_len < target_overlap:
                    overlap_len += sent_lens[new_start]
                    new_start -= 1

                # new_start now points to the first excluded index; real start index is new_start + 1
                start_idx = max(new_start + 1, 0)

            return chunks

        # --- Phase 2: generate chunks (apply sliding window) ---
        for section in parsed_sections:
            h1_title = section["h1_title"]
            h1_intro = section["h1_intro"]
            h2_list = section["h2_children"]

            # Case H1: whenever this H1 section has non-empty body text
            # (i.e. lines between this H1 and the next H1), generate at
            # least one standalone chunk for it, regardless of whether
            # it also has H2 children.

            if h1_intro:
                fixed_context_str_h1 = f"# {h1_title}"
                h1_intro_parts = split_content_with_window(
                    fixed_context_str_h1, h1_intro, MAX_CHUNK_CHARS
                )

                for part_content in h1_intro_parts:
                    chunk_index += 1
                    content = f"{fixed_context_str_h1}\n{part_content}"
                    hash_value = hashlib.sha256(content.encode("utf-8")).hexdigest()

                    all_embedding_chunks.append(
                        ContextTextParagraphEmbeddingData(
                            source_file=filename,
                            content_type="h1_standalone",
                            h1_title=h1_title,
                            h2_title="",
                            h1_content=part_content,
                            h2_content="",
                            content=content,
                            hash=hash_value,
                            chunk_index=chunk_index,
                        )
                    )

            # Case H2: H1 has H2 children → generate H2 chunks with H1 intro as context
            if h2_list:
                for h2 in h2_list:
                    # 1. Build the fixed context portion (prepended when embedding)
                    # Fixed part = H1 title + (possibly trimmed) H1 intro + H2 title
                    fixed_context_str, trimmed_h1_intro = _build_context_with_budget(
                        h1_title=h1_title,
                        h1_intro=h1_intro,
                        h2_title=h2["h2_title"],
                        max_chars=MAX_CHUNK_CHARS,
                    )

                    # 2. Body content
                    original_h2_content = h2["h2_content"]

                    # 3. Apply sliding window over the body content.
                    # Note: fixed_context_str is used only for length budgeting, the function returns body segments.
                    content_parts = split_content_with_window(
                        fixed_context_str, original_h2_content, MAX_CHUNK_CHARS
                    )

                    # 4. Create a chunk object for each body segment
                    for part_content in content_parts:
                        chunk_index += 1

                        # Build full semantic text "H1 title + H1 intro + H2 title + H2 body segment"
                        content = f"{fixed_context_str}\n{part_content}"
                        hash_value = hashlib.sha256(content.encode("utf-8")).hexdigest()

                        all_embedding_chunks.append(
                            ContextTextParagraphEmbeddingData(
                                source_file=filename,
                                content_type="h2_with_h1_context",
                                h1_title=h1_title,
                                h2_title=h2["h2_title"],
                                h1_content=trimmed_h1_intro,  # Possibly trimmed H1 intro as context
                                h2_content=part_content,  # Main content segment
                                content=content,  # Final content used for embedding and retrieval
                                hash=hash_value,
                                chunk_index=chunk_index,
                            )
                        )

        return all_embedding_chunks

    def save_chunks_to_json(self, all_chunk_data: List[ContextTextParagraphEmbeddingData]):
        # Save JSON (file name only reflects the method name, without sub-domain prefix)
        json_output_path = os.path.join(os.path.dirname(self.db_path), "ContextText2Vec.json")
        os.makedirs(os.path.dirname(json_output_path), exist_ok=True)
        
        chunk_json_data = []
        for chunk_data in all_chunk_data:
            chunk_json_data.append({
                "source_file": chunk_data.source_file,
                "chunk_index": chunk_data.chunk_index,  
                "content_type": chunk_data.content_type,
                "h1_title": chunk_data.h1_title,
                "h2_title": chunk_data.h2_title,
                "h1_content": chunk_data.h1_content,
                "h2_content": chunk_data.h2_content,
                "content": chunk_data.content,
                "hash": chunk_data.hash,
                "type": "context_text"
            })
        
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(chunk_json_data, f, ensure_ascii=False, indent=4)

    def run(self, force_reset: bool = False):
        # 1. Read and split all markdown files
        md_files = self.get_md_files()
        if not md_files:
            return

        all_chunk_data = []
        for filename in md_files:
            input_path = os.path.join(self.input_dir, filename)
            chunks = self.extract_chunks_from_markdown(file_path=input_path, filename=filename)
            all_chunk_data.extend(chunks)
        
        # 2. Deduplicate by content hash
        seen_hashes = set()
        unique_chunks = []
        duplicate_count = 0

        for chunk in all_chunk_data:
            if chunk.hash not in seen_hashes:
                seen_hashes.add(chunk.hash)
                unique_chunks.append(chunk)
            else:
                duplicate_count += 1
        
        all_chunk_data = unique_chunks
        if not all_chunk_data:
            return

        # 3. Initialize Milvus collection
        client = MilvusClient(self.db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS)

        # Optional: drop and rebuild collection for a clean reindex
        if force_reset and client.has_collection(self.collection_name):
            client.drop_collection(self.collection_name)

        # Create collection if needed
        if not client.has_collection(self.collection_name):
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
            schema.add_field("id", DataType.VARCHAR, max_length=128, is_primary=True)
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("source_file", DataType.VARCHAR, max_length=512)
            schema.add_field("content", DataType.VARCHAR, max_length=8192)
            schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)

            index_params = client.prepare_index_params()
            index_params.add_index(field_name="dense", index_type="AUTOINDEX", metric_type="COSINE")
            index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")

            client.create_collection(collection_name=self.collection_name, schema=schema, index_params=index_params)

        # 4. Incremental check against existing collection:
        #    Only keep chunks whose hash (primary key `id`) is not yet present.
        def _filter_existing_hashes(chunks: List[ContextTextParagraphEmbeddingData]) -> List[ContextTextParagraphEmbeddingData]:
            if not chunks:
                return []
            all_hashes = [c.hash for c in chunks]
            existing_ids = set()
            batch_size = 512
            for i in range(0, len(all_hashes), batch_size):
                sub_hashes = all_hashes[i:i + batch_size]
                filter_expr = "id in [" + ",".join(f'"{h}"' for h in sub_hashes) + "]"
                try:
                    results = client.query(
                        collection_name=self.collection_name,
                        filter=filter_expr,
                        output_fields=["id"],
                    )
                    for r in results:
                        _id = r.get("id")
                        if _id is not None:
                            existing_ids.add(_id)
                except Exception:
                    # If query fails, break and keep remaining chunks (best-effort incremental indexing).
                    break

            if not existing_ids:
                return chunks
            return [c for c in chunks if c.hash not in existing_ids]

        all_chunk_data = _filter_existing_hashes(all_chunk_data)

        # 5. Batch embedding and insertion

        total_chunks = len(all_chunk_data)
        
        for i in range(0, total_chunks, self.batch_size):
            batch_chunks = all_chunk_data[i : i + self.batch_size]
            # Batch embedding: use the unified content field
            batch_contents = [chunk.content.strip() for chunk in batch_chunks]
            
            # Compute embeddings
            embeddings = self.embedding_model.get_vector(batch_contents, return_sparse=True)
            dense_vecs = embeddings['dense_vecs']
            sparse_vecs = embeddings['lexical_weights']
            
            if hasattr(dense_vecs, 'tolist'):
                dense_vecs = dense_vecs.tolist()
            
            # Assemble data rows to insert
            data_to_insert = []
            for j, chunk in enumerate(batch_chunks):
                entry = {
                    "id": chunk.hash,
                    "dense": dense_vecs[j],
                    "sparse": sparse_vecs[j],
                    "source_file": chunk.source_file,
                    "chunk_index": chunk.chunk_index,
                    "content_type": chunk.content_type,
                    "h1_title": chunk.h1_title,
                    "h2_title": chunk.h2_title,
                    "h1_content": chunk.h1_content,
                    "h2_content": chunk.h2_content,
                    "content": chunk.content,
                    "type": "context_text"
                }
                data_to_insert.append(entry)
            
            # Insert immediately
            if data_to_insert:
                client.insert(collection_name=self.collection_name, data=data_to_insert)
        client.close()
        if self.save_json_backup:
            self.save_chunks_to_json(all_chunk_data)