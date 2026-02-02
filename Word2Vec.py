import numpy as np

WINDOW_SIZE = 5
EMBEDDING_DIM = 50
LR = 30

np.random.seed(42)

def v_dif(ctext, p,u, vocab_ln, text_ln) :
    dv = np.zeros((vocab_ln, EMBEDDING_DIM))
    imin = 0
    imax = text_ln
    for i in range(imin, imax):
        u_sum = 0
        c = ctext[i]
        u_sum = p[c] @ u

        jmin = max(0, i - WINDOW_SIZE)
        jmax = min(text_ln, i + WINDOW_SIZE)
        for j in range(jmin, jmax):
            if j == i:
                continue
            o = ctext[j]
            dv[c] += u[o] - u_sum
    dv = -dv / text_ln
    return dv


def u_dif(ctext, p,v,vocab_ln,text_ln):
    du = np.zeros((vocab_ln, EMBEDDING_DIM))
    imin = 0
    imax = text_ln
    for i in range(imin, imax):
        u_sum = 0
        c = ctext[i]
        jmin = max(0, i - WINDOW_SIZE)
        jmax = min(text_ln, i + WINDOW_SIZE)
        for j in range(jmin, jmax):
            if j == i:
                continue
            o = ctext[j]
            du[o] += v[c]
            delta = np.expand_dims(p[c], 1) @ np.expand_dims(v[c], 1).T
            du -= delta * WINDOW_SIZE * 2
        du = -du / text_ln
    return du


def train(text: str):
    """
    return: w2v_dict: dict
            - key: string (word)
            - value: np.array (embedding)
    """
    text = text.strip().split()
    text_ln = len(text)
    vocab = set(text)
    vocab_ln = len(vocab)
    id_word = {id: item for id, item in enumerate(vocab)}
    word_id = {id_word[item]: item for item in id_word}
    ctext = [word_id[item] for item in text]
    v = np.random.rand(vocab_ln, EMBEDDING_DIM)
    u = np.random.rand(vocab_ln, EMBEDDING_DIM)
       # словарь слово - позиция
    word_pos = {}
    for i in range(text_ln):
        item_id = word_id[text[i]]
        if item_id in word_pos:
            word_pos[item_id].append(i)
        else:
            word_pos[item_id] = [i]

    for it in range(30):
        uv = np.exp(v @ u.T)
        s = np.sum(uv, axis=1)
        p = uv / np.expand_dims(s, axis=1)
        dv = v_dif(ctext,p,u,vocab_ln,text_ln)
        du = u_dif(ctext,p,v,vocab_ln,text_ln)
        v = v - LR * dv
        u = u - LR * du

    v = (v + u) / 2
    w2v_dict = {id_word[i]: v[i] for i in range(vocab_ln)}
    return w2v_dict

import  time

start_time = time.time()

text = " a man and a woman received mostly positive reviews gender identity refers to an individual personal sense of identity as man or               woman man and woman arrested after male attacked a man and a woman both aged in their thirty in nature man and woman i examine the               representation of men and women by focussing on the grammatical behaviour of the noun lemmas man and woman examined the frequency with               the words man men and woman women bachelor and spinster extend to basic terms for male and female human beings she looked at man woman               and boy girl and found that negative words are used more frequently with woman girl than with man boy the four directions are the               directions north east south and west appears to rotate around an axis passing through the north and south poles of the earth in these               locations whether the sun is moving from east to west through north or south by watching its movements the sun rises either north or               south of true east and sets north or south of true west for all locations the sun is seen to rise north of east and set north of west               analogue watch can be used to locate north and south this axis intersects the sphere at the north and south poles which appear to the               observer to lie directly above due north and south respectively on the horizon morning precedes afternoon evening and night in the               sequence of a day also true for evening and night night or nighttime is the period of darkness from sunset to sunrise unlike good               morning good afternoon and good evening good night is not used as a greeting what are the time ranges for morning afternoon evening               night and do they change with location or the seasons empire was ruled by an emperor king an emperor was also king grand prince was               reserved for an emperor or king grand prince in some languages is title before emperor and king start with the king or queen despite               they were an emperor or empress a queen regnant is a female monarch equivalent in rank to a king at the top of the hierarchy of royal               titles is the king and queen the relatives of the king and queen known as prince and princess only last royal titles work what the king               and queen actually do prince became a king a prince the male child of the king limited palette consisting of red yellow black and white               a mixture of yellow and black will appear as a variety of green basic colors include black white red green blue and yellow set of twelve               lack gray white pink red orange yellow green blue nonspectral colors are the colors gray black and white the antonym of white is black               black and white also appealed to architects tied with black and white black and white often represent the contrast between light and               darkness day and night male and female calendar are generally recognized spring summer autumn or fall and winter four seasons winter               spring summer autumn fall in the middle of summer and winter number of seasons between summer and winter can number from one to three               universally translated as spring summer autumn and winter but actually begin much earlier autumn is the season between summer and winter               lasting from march to june or from september to december summer is the season between spring and autumn from june to september or from               december to march winter spring summer and autumn are the seasons of the year december january and february are the winter months march               april and may are the spring months june july and august are the summer months day to learn about days weeks months and years twelve months               ake year seven days make week days fit into a week into a month and into a year each new day starts at midnight days in some months to make               them all add up to one year"
train(text)

end_time = time.time()
print("Время ", end_time - start_time)