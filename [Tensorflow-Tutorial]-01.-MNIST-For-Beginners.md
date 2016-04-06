#[MNIST For ML Beginners](https://www.tensorflow.org/versions/r0.7/tutorials/mnist/beginners/index.html)
이 튜토리얼은 머신러닝과 텐서플로우를 처음 접하는 사람을 위해 만들어졌습니다. 
이미 MNIST가 무엇인지 알고 있고, 또 softmax(multinomial logistic, 다항 로지스틱) 회귀에 대해 알고 있다면 [faster paced tutorial](https://www.tensorflow.org/versions/r0.7/tutorials/mnist/pros/index.html)을 보시는 것이 좋습니다.
이 튜토리얼을 진행하기 전에 먼저 [Tensorflow를 설치](https://www.tensorflow.org/versions/r0.7/get_started/os_setup.html)해 주십시오.

누구든지 프로그래밍을 배울 때, 전통적으로 최초로 만드는 기능은 "Hello World."를 화면에 출력하는 것입니다.
마치 프로그래밍에 Hello World가 있듯이 처음으로 머신러닝을 공부하는 사람에게는 MNIST가 있습니다.

MNIST는 간단한 컴퓨터 비젼 데이터들입니다. 아래와 같이 필기체 숫자의 이미지들로 이루어져 있습니다.

![MNIST](https://www.tensorflow.org/versions/r0.7/images/MNIST.png)

그리고 각 이미지가 어떤 숫자인지 나타내는 Label도 포함되어 있습니다. 예를 들어 위 이미지들의 Label은 5, 0, 4, 1 입니다.

이 튜토리얼에서 우리는 MNIST 이미지를 학습하고 또 각 이미지가 어떤 숫자인지 예측하는 모델을 만들 것입니다.
아직까지 우리의 목적은 정말로 정교한 모델을 만드는 것은 아니라 텐서플로우에 한발 내딛는 것입니다. 
그러므로 우리는 매우 간단한 모델, Softmax Regression 이라 불리는 것부터 시작해볼 것입니다.

---
##The MNIST Data
MNIST 데이터는 [Yann LeCun의 웹사이트](http://yann.lecun.com/exdb/mnist/)에서 제공하고 있습니다.
편의를 위해 MNIST 데이터를 다운로드 받고 설치하는 파이썬 코드를 만들어 뒀습니다.
[이 코드](https://www.tensorflow.org/code/tensorflow/examples/tutorials/mnist/input_data.py)를 다운로드 받고 아래와 같이 import 하거나 혹은 간단히 복사/붙여넣기를 한 후 사용하면 됩니다.

```python
from tensorflow.examples.tutorials.mnist import input_data
mnist = input_data.read_data_sets("MNIST_data/", one_hot=True)
```

다운로드 받은 데이터는 아래와 같은 3가지 파트로 나뉘어져 있습니다.

1. 55,000개의 학습 데이터 (**mnist.train**) : supervised training에 사용될 학습용 데이터입니다.
2. 10,000개의 테스트 데이터 (**mnist.test**)
3. 5,000개의 검증 데이터 (**mnist.validation**)

위와 같이 학습, 테스트, 검증으로의 구분은 매우 중요하고, 또 머신러닝에 있어선 기본이 되는 것입니다.
무엇을 학습해야하는지 알지 못하는 상황이라면 정확한 모델을 만들기 힘들기 때문입니다.
(Unsupervised learning을 위한 알고리즘도 있으나 튜토리얼을 벗어나는 주제이므로 넘어갑니다.)

앞서 언급했듯이, 모든 MNIST 데이터는 두가지 데이터를 갖고 있습니다. 필기 숫자 이미지와 그것이 어떤 숫자인지 나타내는 라벨입니다.
앞으로 우리는 이미지를 `xs`, 라벨을 `ys` 라고 부르겠습니다.
학습 데이터와 테스트 데이터 모두 `xs`와 `ys`를 갖고 있습니다. 예를 들어 학습데이터의 `xs`는 **mnist.train.images**, `ys`는 **mnist.train.labes** 로 접근할 수 있습니다.

각 이미지는 28 * 28 픽셀로 이루어져 있으며 아래와 같이 숫자의 배열로 나타낼 수 있습니다.

![MNIST_image](https://www.tensorflow.org/versions/r0.7/images/MNIST-Matrix.png)

이 28 * 28 크기의 배열을 784개의 숫자의 리스트로 이을 수 있습니다. 어떤 방식으로 배열을 펼지는 상관없습니다. 다만 모든 이미지에 대해 동일한 방법을 적용시키기만 하면 됩니다.

이와 관련해서 Feature Extraction - 특징 추출 에 관해 검색해 보면 다양한 내용을 알 수 있습니다. 
Gray-scale 이미지를 숫자로 된 이차원 배열로 나타내는 것은 매우 기본적인 방법입니다.
Gray-scale의 rgb는 항상 같은 값을 나타내므로 픽셀 하나를 배열의 한 요소로 잡고 이미지를 구성하는 픽셀의 크기와 동일한 크기의 배열을 만들어 거기에 각 픽셀에 해당하는 rgb 값을 할당하면 
이미지의 기본적인 특징이 추출됩니다.

이 관점에서, 하나의 MNIST 이미지는 784 차원 벡터 공간에서 하나의 점으로 나타낼 수 있습니다. 모든 MNIST 이미지는 784차원 벡터 공간에서 여러개의 점으로 나타나겠지요.
(x) 좌표는 일차원 그래프 상에서 하나의 점을 나타냅니다.
마찬가지로 (x, y) 좌표는 이차원 그래프, (x, y, z)는 삼차원 그래프에서 하나의 점을 나타냅니다.
784개의 변수를 특징으로 갖는 MNIST 이미지는 784 차원 그래프에서 하나의 점을 나타냅니다.
784개의 벡터로 이루어진 벡터 공간에서 한 MNIST 이미지는 하나의 점을 나타냅니다.
더 자세한 내용은 [여기](http://colah.github.io/posts/2014-10-Visualizing-MNIST/)를 참고해주세요.

Flattening the data throws away information about the 2D structure of the image. Isn't bad? Well, the best computer vision methods do exploit this structure, and we will in later tutorials. But the simple method we will be using here, a softmax regression, won't.

**mnist.train.images**는 `[55000, 784]` 형태의 Tensor로 표현됩니다. 여기서 Tensor는 n-차원 배열을 말합니다.
텐서에 대해서는 [이 포스트](https://gist.githubusercontent.com/haje01/202ac276bace4b25dd3f/raw/17b5ecd7764991990156cd589de689a5093a010c/TensorFlow%2520%25EC%258B%259C%25EC%259E%2591%25ED%2595%2598%25EA%25B8%25B0.md)에서 아래와 같이 설명하고 있습니다.

> 텐서(Tensor)는 과학과 공학 등 다양한 분야에서 이전부터 쓰이던 개념입니다. 수학에서는 [임의의 기하 구조를 좌표 독립적으로 표현](http://ghebook.blogspot.kr/2011/06/tensor.html)하기 위한 표기법으로 알려져 있지만, 분야마다 조금씩 다른 의미로 사용됩니다. 여기에서는 *학습 데이터가 저장되는 다차원 배열* 정도로 이해하시면 되겠습니다.

첫번째 차원은 이미지 자체를 의미하고 두번째 차원은 각 이미지의 픽셀에 해당하는 값을 의미합니다. 텐서의 각 요소는 이미지의 각 픽셀의 색의 강도(intensity)를 0에서 1로 표현한 값입니다. (위에서 설명한 784 차원의 특징)

![mnist_train_images_tensor](https://www.tensorflow.org/versions/r0.7/images/mnist-train-xs.png)

각 이미지에 해당하는 MNIST의 라벨은 0에서 9사이의 숫자값으로 이루어져 있으며, 이미지로 나타난 숫자값을 나타냅니다. 이 튜토리얼에서는 라벨들을 **one-hot vectors**로 표현합니다. **one-hot vectors**란 대부분의 차원이 0으로 이루어지고, 단 한개의 차원이 1로 구성된 행렬을 말합니다. 여기서 숫자*n*은 벡터에서 *n*번째 차원이 1이고 나머지는 0인 벡터로 표현됩니다. 예를 들어 숫자**3**은 **[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]**으로 표현됩니다. 따라서 **mnist.train.labels**는 **[55000, 10]** 차원의 실수형 배열로 나타낼 수 있습니다.

![mnist_train_ys_tensor](https://www.tensorflow.org/versions/r0.7/images/mnist-train-ys.png)

이제 우리는 모델을 만들 준비가 끝났습니다!

##Softmax Regressions

우리는 이미 MNIST가 0에서 9까지의 숫자로 이루어진 이미지라는 것을 알고 있습니다. 우리는 MNIST의 숫자 이미지를 보고 그것이 특정한 숫자일 확률을 부여하고자 합니다. 예를 들어 숫자 9 이미지가 있을 때, 그 이미지가 숫자 9일 확률은 80%이고, 숫자 8일 확률은 5%, 그리고 나머지 숫자들에 대해선 고려하지 않아도 될만한 확률이 주어진다면 우리는 쉽게 그 이미지가 9라고 추측할 수 있습니다. 

위의 예는 softmax regression의 매우 기초적인 사용례입니다. 만약 당신이 어떤 객체에 그건이 다른 어떤 것일 확률을 부여하고 싶다면 softmax를 사용하면 됩니다. 만약 나중에 우리가 좀더 복잡한 모델을 훈련한다고 하여도 최종적으로는 그것 역시 softmax에서 파생된 한 단계입니다. 

softmax regression은 두 단계로 나눌 수 있습니다. 첫번째는 입력한 evidence들을 모아서 특정한 계층들을 만들고, 그 다음으로는 각 evidence들을 토대로 확률을 산정하는 것입니다. 

evidence들(주어진 이미지)을 특정 계층으로 집계하기 위해서는 주어진 이미지들의 픽셀 강도(pixel intensities)들을 weight sum(가중합) 해야 합니다. [만약 evidence의 상태가 좋다면 가중치는 양수가 되어 evidence이 가산되어야 하며, evidence이 라벨과는 다른 형태로 보일 가능성이 높다면 가중치는 음수가 되어 해당 evidence은 감산되어야 합니다.](The weight is negative if that pixel having a high intensity is evidence against the iage being in that class, and positive if it is evidence in favor.)

아래 다이어그램은 한 모델이 각각의 계층들(숫자 라벨들)로부터 학습한 가중치를 나타낸 것입니다. 빨간색으로 나타난 부분은 음수가중치이고 파란색으로 나타난 부분은 양수가중치입니다.
빨간색으로 나타난 부분은 모델에서 이미지를 판별할 때 픽셀이 있어선 안될 부분이고 파란색으로 나타난 부분은 픽셀이 있어야 할 부분입니다. [[1]]([1])

![diagram_weight](https://www.tensorflow.org/versions/r0.7/images/softmax-weights.png)

We also add some extra evidence called a bias. Basically, we want to be able to say that some things are more likely independent of the input. The result is that the evidence for a class *i* given an input *x* is:

```TeX
\text{evidence}_i = \sum_j W_{i,~ j} x_j + b_i
```

where *Wi* is the weights and *bi* is the bias for class *i* is an index for summing over the pixels in our input image *x*. We then convert the evidence tallies into our predicted probabilities *y* using the "softmax" function:

```TeX
y = \text{softmax}(\text{evidence})
```



[1] 가중치를 뽑아내는 부분은 추가적인 수정이 필요합니다. NOTE:hyegeun