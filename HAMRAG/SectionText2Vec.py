import os
import re
import json
import hashlib
import numpy as np
from pymilvus import MilvusClient, DataType
from dataclasses import dataclass
from typing import List
from tqdm import tqdm
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser.text.sentence import CHUNKING_REGEX
from llama_index.core.node_parser.text.utils import split_by_regex, split_by_sentence_tokenizer
from lib.tool import TextEmbedder
from lib.milvus_grpc_options import MILVUS_LITE_GRPC_OPTIONS

# Max total characters for (titles + body) per chunk (roughly aligned with BGE-M3 limit)
MAX_CHUNK_CHARS = 8000
# Target overlap ratio between adjacent chunks (body text only)
OVERLAP_RATIO = 0.15

@dataclass

class SectionTextParagraphEmbeddingData:
    source_file: str
    chunk_index: int
    h1_title: str            
    h2_title: str 
    content: str
    hash: str

class SectionText2Vec:
    def __init__(self,
                model_path: str,
                input_dir: str,
                db_path: str = "VectorDatabase",
                batch_size: int = 64,
                collection_name: str = "SectionText2Vec",
                save_json_backup: bool = True):

        self.batch_size = batch_size   
        self.input_dir = input_dir
        self.save_json_backup = save_json_backup
        self.db_path = os.path.join(db_path, "SectionText2Vec.db")
        self.collection_name = collection_name

        # Same SentenceSplitter settings as ContextText2Vec / MRAGIndexer (256-token units before merge).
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

    def extract_chunks_from_markdown(self, file_path: str, filename: str) -> List[SectionTextParagraphEmbeddingData]:
        """
        Split markdown into section-level chunks.
        Each chunk is built from:
        - current heading
        - all ancestor headings
        - text content under the current heading
        and flushed when a new heading is encountered.
        """
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                # Remove image links
                content = re.sub(r"!\[.*?\]\(.*?\)", "", content)
                if not content:
                    return []
        except Exception:
            return []

        lines = content.split("\n")
        embedding_chunks: List[SectionTextParagraphEmbeddingData] = []
        chunk_index = 0

        def _split_into_sentences(text: str) -> List[str]:
            """
            Same sentence splitting behavior as ContextText2Vec:
            1) LlamaIndex SentenceSplitter._split(256)
            2) fallback to sentence tokenizer
            3) fallback to CHUNKING_REGEX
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

        def _split_content_with_window(context_str: str, main_content: str, max_chars: int) -> List[str]:
            """
            Sentence-aware sliding window splitting.
            If context + body exceeds max_chars, split body into windows with ~15% overlap.
            """
            full_len = len(context_str) + len(main_content)
            if full_len <= max_chars:
                return [main_content]

            available_len = max_chars - len(context_str)
            if available_len < 2000:
                available_len = 2000

            sentences = _split_into_sentences(main_content)
            if not sentences:
                return [main_content]

            sent_lens = [len(s) for s in sentences]
            n = len(sentences)
            chunks: List[str] = []
            start_idx = 0

            while start_idx < n:
                cur_len = 0
                end_idx = start_idx

                while end_idx < n:
                    if cur_len + sent_lens[end_idx] <= available_len or cur_len == 0:
                        cur_len += sent_lens[end_idx]
                        end_idx += 1
                    else:
                        break

                if end_idx == start_idx:
                    end_idx = start_idx + 1
                    cur_len = sent_lens[start_idx]

                chunk_text = "".join(sentences[start_idx:end_idx]).strip()
                if chunk_text:
                    chunks.append(chunk_text)

                if end_idx >= n:
                    break

                target_overlap = int(cur_len * OVERLAP_RATIO)
                if target_overlap <= 0:
                    target_overlap = 1

                overlap_len = 0
                new_start = end_idx - 1
                while new_start > start_idx and overlap_len < target_overlap:
                    overlap_len += sent_lens[new_start]
                    new_start -= 1

                start_idx = max(new_start + 1, 0)

            return chunks

        # Keep heading path limited to H1/H2 only.
        heading_path = {}
        current_section_level = None
        section_buffer: List[str] = []

        def _flush_section():
            nonlocal chunk_index, section_buffer
            if current_section_level is None:
                return
            section_text = "\n".join(section_buffer).strip()
            if not section_text:
                section_buffer = []
                return

            # Build heading context lines using only H1/H2.
            title_lines = []
            for lv in range(1, min(current_section_level, 2) + 1):
                t = heading_path.get(lv, "")
                if t:
                    title_lines.append(f"{'#' * lv} {t}")

            context_str = "\n".join(title_lines) if title_lines else ""
            content_parts = _split_content_with_window(context_str, section_text, MAX_CHUNK_CHARS)

            for part_content in content_parts:
                if not part_content:
                    continue
                final_content = "\n".join(title_lines + [part_content]) if title_lines else part_content

                chunk_index += 1
                content_hash = hashlib.sha256(final_content.encode("utf-8")).hexdigest()
                embedding_chunks.append(
                    SectionTextParagraphEmbeddingData(
                        source_file=filename,
                        h1_title=heading_path.get(1, ""),
                        h2_title=heading_path.get(2, ""),
                        content=final_content,
                        hash=content_hash,
                        chunk_index=chunk_index,
                    )
                )
            section_buffer = []

        for line in lines:
            stripped = line.strip()
            # Only H1/H2 act as structural boundaries.
            m = re.match(r"^(#{1,2})\s+(.*)$", stripped)
            if m:
                _flush_section()

                level = len(m.group(1))
                title = m.group(2).strip()
                current_section_level = level

                # Set current level title and clear deeper descendants.
                heading_path[level] = title
                for lv in list(heading_path.keys()):
                    if lv > level:
                        del heading_path[lv]
                continue

            # Collect all lines under current H1/H2 section (including deeper markdown headings as plain text).
            if current_section_level is not None:
                section_buffer.append(line)

        # flush remaining section at EOF
        _flush_section()

        return embedding_chunks

    def process_chunk(self, chunk_data: SectionTextParagraphEmbeddingData):
        if self.embedding_model is None:
            return None
        try:
            embedding = self.embedding_model.get_vector(chunk_data.content)
            return np.array(embedding, dtype=np.float32)
        except Exception:
            return None

    def save_chunks_to_json(self, all_chunk_data: List[SectionTextParagraphEmbeddingData]):
        # Save JSON backup to disk
        json_output_path = os.path.join(os.path.dirname(self.db_path), "SectionText2Vec.json")
        os.makedirs(os.path.dirname(json_output_path), exist_ok=True)
        
        chunk_json_data = []
        for chunk_data in all_chunk_data:
            chunk_json_data.append({
                "source_file": chunk_data.source_file,
                "chunk_index": chunk_data.chunk_index,  
                "h1_title": chunk_data.h1_title,
                "h2_title": chunk_data.h2_title,
                "content": chunk_data.content,
                "hash": chunk_data.hash,
                "type": "text"
            })
        
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(chunk_json_data, f, ensure_ascii=False, indent=4)

    def run(self, force_reset: bool = False):
        md_files = self.get_md_files()
        if not md_files:
            print(f"[SectionText2Vec] No markdown files found under {self.input_dir}")
            return

        all_chunk_data = []
        for filename in tqdm(md_files, desc="SectionText2Vec: splitting markdown"):
            input_path = os.path.join(self.input_dir, filename)
            chunk = self.extract_chunks_from_markdown(file_path=input_path, filename=filename)
            all_chunk_data.extend(chunk)

        print(f"[SectionText2Vec] total raw chunks: {len(all_chunk_data)}")
        # Deduplication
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
        print(f"[SectionText2Vec] unique chunks after in-run dedup: {len(all_chunk_data)}, removed duplicates: {duplicate_count}")
        # 3. Initialize Milvus
        client = MilvusClient(self.db_path, grpc_options=MILVUS_LITE_GRPC_OPTIONS)

        # Optional: drop and rebuild collection for a clean reindex
        if force_reset and client.has_collection(self.collection_name):
            client.drop_collection(self.collection_name)

        # Check whether the collection needs to be created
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
        #    After we have all chunks for this run, query Milvus by primary key (id = hash)
        #    and only keep chunks that are not yet indexed.
        def _filter_existing_hashes(chunks: List[SectionTextParagraphEmbeddingData]) -> List[SectionTextParagraphEmbeddingData]:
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
                    # If any query fails, stop filtering and fall back to inserting all remaining chunks.
                    break

            if not existing_ids:
                return chunks
            return [c for c in chunks if c.hash not in existing_ids]

        all_chunk_data = _filter_existing_hashes(all_chunk_data)
        print(f"[SectionText2Vec] new chunks to index after DB check: {len(all_chunk_data)}")

        # 5. Batch embedding and insertion
        total_chunks = len(all_chunk_data)
        if total_chunks == 0:
            print("[SectionText2Vec] No chunks to index, exiting.")
            client.close()
            return

        print(f"[SectionText2Vec] start embedding and inserting, total chunks: {total_chunks}, batch_size: {self.batch_size}")
        for i in tqdm(range(0, total_chunks, self.batch_size), desc="SectionText2Vec: embedding & inserting"):
            batch_chunks = all_chunk_data[i : i + self.batch_size]
            batch_contents = [chunk.content for chunk in batch_chunks]
            
            # Batch embedding
            embeddings = self.embedding_model.get_vector(batch_contents, return_sparse=True)
            dense_vecs = embeddings['dense_vecs']
            sparse_vecs = embeddings['lexical_weights']

            # Ensure embeddings is a list of lists or numpy array
            if hasattr(dense_vecs, 'tolist'):
                dense_vecs = dense_vecs.tolist()
            
            data_to_insert = []
            for j, chunk in enumerate(batch_chunks):
                
                entry = {
                    "id": chunk.hash,
                    "dense": dense_vecs[j],
                    "sparse": sparse_vecs[j],
                    "source_file": chunk.source_file,
                    "chunk_index": chunk.chunk_index,
                    "h1_title": chunk.h1_title or "",
                    "h2_title": chunk.h2_title or "",
                    "content": chunk.content,
                    "type": "text"
                }
                
                data_to_insert.append(entry)
            
            if data_to_insert:
                client.insert(collection_name=self.collection_name, data=data_to_insert)
        
        client.close()
        
        if self.save_json_backup:
            self.save_chunks_to_json(all_chunk_data)