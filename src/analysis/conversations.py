from typing import Optional, Literal


def print_conversation(df, conversation_id, speaker: Optional[Literal['agent', 'client']] = None):
    conversation = df.loc[df.conversation_id == conversation_id]

    if speaker is not None:
        conversation = conversation[conversation.speaker == speaker]

    conversation = conversation.sort_values('date_time')[['speaker', 'text']]
    print('\n'.join([f"[{row['speaker']}] {row['text']}" for _, row in conversation.iterrows()]))


def subset_speaker(df, speaker):
    return (df[df['speaker'] == speaker]
            .drop(columns=['speaker'])
            .sort_values(['conversation_id', 'date_time'])
            .reset_index(drop=True))
