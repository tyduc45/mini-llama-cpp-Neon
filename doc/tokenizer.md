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
- train：统计vocab中所有相邻word ，合并， 并记录合并规则
合并规则： h e l l o {rule: {h ，e}, count:1} he合并方式单词中出现了一次
- 有一个叫做merge_rank_的hash table专门记录合并规则
- 继续合并， 如果出现相同的合并规则， 合并次数 count + 1
当rank的count相同的时候， 先出现的排在merge_rank的前面， 后出现的排在后面，每次从头上取得，因此先被拿到的
是词表中优先形成高频组合的字符组合， 容易形成知识或常用语，用于提高模型表现

encode： 本质上就是再输入的文本中， 尽可能的匹配词表中优先形成高频组合的字符组合
所以要现在两个特殊文本之间截取有效文本， 在有效文本中， 顺序遍历所有相邻字符， 看相邻字符最先匹配那一个组合

