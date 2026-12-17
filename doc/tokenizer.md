# tokenizer 
- tokenizer 是一个把语句转换成int张量的模块
- 因此输入时字符串， 输出是张量
- 人类可读文本， 不可读张量， 所以 从文本到张量就是encode ， 反过来就是decode

# 术语
- Token：文本被切分后得到的基本处理单位。
- Vocabulary（词表）：记录每个 Token 与其张量中的int值之间映射关系的集合。
- Token ID：Token 在词表中对应的整数编号。

# 序列标记
- bos：begin of sequence
- eos: end of sequence
- unk: unknown,用户输入中的不在词表中的词汇



