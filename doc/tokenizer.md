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


# bpe tokenizer
- there :先按字符切分 t h e r e
- 统计所有相邻的 字符， th 1 he 1 er 1 re 1
- here
- th 1 he 2 er 2 re 2
选出出现频率最高的一对相邻 Token ： 选择 he，可是有三个，选择哪一个呢？
将合并规则记录到规则列表（Merges）？合并规则， 合并规则就是合并相邻的字符为一个词源啊，我难道吧”合并规则就是合并相邻的字符为一个词源“这个字符串写进rule这份std::vector<std::string>?