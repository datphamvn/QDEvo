# Summary of Parameter Values for Example Methods


This document summarizes the main parameter values (including LLM settings) for the optimization methods used in the `example/raw_bi_kp/` directory.


- `max_sample_nums=300`
- `max_generations=100`
- `pop_size=30`
- `num_samplers=1`
- `num_evaluators=1`
- `selection_num=2`
- Profiler: `log_dir` is set to the method name (e.g., `logs/meoh`), `log_style='simple'`, `num_objs=2`
## MEoH, MOEAD, NSGA2
- LLM: `OpenAIAPI` (OpenAI-compatible), model from `$OPENAI_MODEL`, timeout: `60`
- `max_sample_nums=300`
- `max_generations=100`
- `pop_size=30`
- `num_samplers=1`
- `num_evaluators=1`
- `selection_num=2`
- Profiler: `log_dir` is set to the method name (e.g., `logs/meoh`), `log_style='simple'`, `num_objs=2`
- `max_sample_nums=300`
- `max_generations=100`
- `pop_size=30`
- `num_samplers=1`
- `num_evaluators=1`
- `selection_num=2`
- Profiler: `log_dir` is set to the method name (e.g., `logs/meoh`), `log_style='simple'`, `num_objs=2`


- `max_sample_nums=300`
- `max_generations=100`
- `init_pop_size=10`
- `selection_num=2`
- `objs_num=2`
- Evolution parameters:
  - `use_crossover=True`
  - `use_mutation=True`
  - `use_mutation_random=True`
  - `use_mutation_reflection=True`
  - `use_mutation_runtime=True`
  - `flash_reflection=True`
  - `comprehensive_reflection=True`
  - `use_repair=False`
- Execution parameters:
  - `debug_mode=False`
- Profiler: `log_dir='logs/qdevo'`, `log_style='simple'`, `num_objs=2`
## QDEvo
- LLM: `OpenAIAPI` (OpenAI-compatible), model from `$OPENAI_MODEL`, timeout: `60`
- Embedding: `EmbeddingsApi` (OpenAI-compatible `/v1/embeddings`), model from `$EMBEDDING_MODEL`, timeout: `60`
- `max_sample_nums=300`
- `max_generations=100`
- `init_pop_size=10`
- `selection_num=2`
- `objs_num=2`
- Evolution parameters:
  - `use_crossover=True`
  - `use_mutation=True`
  - `use_mutation_random=True`
  - `use_mutation_reflection=True`
  - `use_mutation_runtime=True`
  - `flash_reflection=True`
  - `comprehensive_reflection=True`
  - `use_repair=False`
- Execution parameters:
  - `debug_mode=False`
- Profiler: `log_dir='logs/qdevo'`, `log_style='simple'`, `num_objs=2`
- `max_sample_nums=300`
- `max_generations=100`
- `init_pop_size=10`
- `selection_num=2`
- `objs_num=2`
- Evolution parameters:
  - `use_crossover=True`
  - `use_mutation=True`
  - `use_mutation_random=True`
  - `use_mutation_reflection=True`
  - `use_mutation_runtime=True`
  - `flash_reflection=True`
  - `comprehensive_reflection=True`
  - `use_repair=False`
- Execution parameters:
  - `debug_mode=False`
- Profiler: `log_dir='logs/qdevo'`, `log_style='simple'`, `num_objs=2`
