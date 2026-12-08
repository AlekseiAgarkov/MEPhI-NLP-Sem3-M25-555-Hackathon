Инструкция по извлечению подмножества разговоров:

- запустить `uv build`
- импортировать свой ноутбук
- запустить кластер kaggle с 2xT4 GPU с подключением к интернету
-
загрузить [mephi_nlp_sem3_m25_555_hackathon-0.1.0-py3-none-any.whl](dist%2Fmephi_nlp_sem3_m25_555_hackathon-0.1.0-py3-none-any.whl)
в папку hackathon-deps

![upload_wheel.png](upload_wheel.png)


- загрузить свой датасет из [intent_extraction_subsets](data%2Fintent_extraction_subsets) в agent_conversations_subset

- ![upload_agent_conversation_subset.png](upload_agent_conversation_subset.png)

- загрузить [selected_convos_agents.csv](data%2Fselected_convos_agents.csv) в selected_convos_agents

![upload_selected_convos_agent.png](upload_selected_convos_agent.png)

- запустить ноутбук
- прислать ноутбук после исполнения, agent_reply_summaries.csv и sankey_records.json в Tg или Pull-Request'ом.

![results.png](results.png)